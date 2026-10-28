import asyncio
import base64
from contextlib import asynccontextmanager
import json
from pathlib import Path
import threading
import time
import traceback

import cv2
import numpy as np
from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles


ROOT = Path(__file__).resolve().parent


class Feed:
    def __init__(self, source="0", engine="arcface", demo=False, mirror=True, threshold=None, duration=None, on_admin=None, report=None):
        self.source, self.engine, self.demo = source, engine, demo
        self.mirror, self.threshold, self.duration = mirror, threshold, duration
        self.on_admin, self.report = on_admin, report
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.thread = None
        self.frame = None
        self.sequence = 0
        self.status = "initializing"
        self.error = None
        self.admin_seen = False
        self.samples = []
        self.enrollment = None
        self.detections = {"face_frames": 0, "body_frames": 0, "verified_frames": 0}

    def start(self):
        self.thread = threading.Thread(target=self.run, name="mpov-vision", daemon=True)
        self.thread.start()

    def run(self):
        capture = None
        started = time.monotonic()
        try:
            if not self.demo:
                from .vision import FaceEngine, PersonDetector, Tracker
                faces = FaceEngine(self.engine, self.threshold)
                faces.enroll(ROOT.parent / "known_faces")
                self.enrollment = faces.enrollment
                bodies = PersonDetector()
                tracker = Tracker(faces)
                source = int(self.source) if str(self.source).isdigit() else str(self.source)
                capture = cv2.VideoCapture(source, cv2.CAP_DSHOW) if isinstance(source, int) else cv2.VideoCapture(source)
                if not capture.isOpened():
                    raise RuntimeError(f"Cannot open camera/video source: {self.source}")
                if isinstance(source, int):
                    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                for _ in range(8 if isinstance(source, int) else 0):
                    capture.read()
            ready_at = time.monotonic()
            while not self.stop.is_set():
                began = time.monotonic()
                elapsed = began - ready_at
                if self.duration is not None and elapsed >= self.duration:
                    break
                if self.demo:
                    image, tracks = demo_frame(elapsed, began)
                else:
                    ok, image = capture.read()
                    if not ok:
                        if isinstance(source, int):
                            raise RuntimeError("Camera stopped delivering frames")
                        break
                    if self.mirror and isinstance(source, int):
                        image = cv2.flip(image, 1)
                    height, width = image.shape[:2]
                    if width > 1280:
                        image = cv2.resize(image, (1280, round(height * 1280 / width)))
                    face_rows = faces.detect(image)
                    body_boxes, scores = bodies.detect(image)
                    tracks = tracker.update(image, body_boxes, scores, face_rows)
                    self.detections["face_frames"] += int(len(face_rows) > 0)
                    self.detections["body_frames"] += int(len(body_boxes) > 0)
                    self.detections["verified_frames"] += int(any(track["verified"] for track in tracks))
                    if any(track["verified"] for track in tracks) and not self.admin_seen:
                        self.admin_seen = True
                        if self.on_admin is not None:
                            self.on_admin()
                inference_ms = (time.monotonic() - began) * 1000
                self.samples.append(inference_ms)
                ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if not ok:
                    raise RuntimeError("JPEG encoding failed")
                with self.lock:
                    self.sequence += 1
                    self.frame = {"seq": self.sequence, "width": image.shape[1], "height": image.shape[0], "tracks": tracks, "clock": time.monotonic(), "demo": self.demo, "jpeg": base64.b64encode(encoded).decode("ascii"), "inference_ms": round(inference_ms, 1)}
                    self.status = "running"
                self.stop.wait(max(0, 1 / 15 - (time.monotonic() - began)))
            self.status = "stopped"
        # Surface worker failures to the browser and to timed command-line checks.
        except Exception as error:
            self.error = f"{type(error).__name__}: {error}"
            self.status = "failed"
            traceback.print_exc()
        finally:
            if capture is not None:
                capture.release()
            self.stop.set()
            if self.report:
                report = {"status": self.status, "error": self.error, "engine": self.engine, "demo": self.demo, "frames": self.sequence, "elapsed_seconds": round(time.monotonic() - started, 2), "admin_seen": self.admin_seen, "enrollment": self.enrollment, "detections": self.detections, "median_inference_ms": float(np.median(self.samples)) if self.samples else None, "p95_inference_ms": float(np.percentile(self.samples, 95)) if self.samples else None}
                Path(self.report).parent.mkdir(parents=True, exist_ok=True)
                Path(self.report).write_text(json.dumps(report, indent=2), encoding="utf-8")


def demo_frame(elapsed, now):
    image = np.full((720, 1280, 3), (69, 73, 78), np.uint8)
    for x in (65, 340, 615, 890, 1165):
        cv2.rectangle(image, (x, 70), (x + 170, 460), (112, 109, 105), -1)
        cv2.line(image, (x + 85, 70), (x + 85, 460), (44, 48, 51), 8)
    cv2.rectangle(image, (0, 510), (1280, 720), (43, 48, 53), -1)
    for x in range(-500, 1800, 210):
        cv2.line(image, (640, 490), (x, 720), (62, 66, 69), 1)
    tracks = []
    for index, (cx, cy, radius) in enumerate([(465 + 65 * np.sin(elapsed * 0.4), 270, 47), (920 + 35 * np.cos(elapsed * 0.35), 310, 35)]):
        cx = int(cx)
        cv2.ellipse(image, (cx, cy + 200), (radius * 2, radius * 4), 0, 180, 360, (30, 33, 36), -1)
        cv2.circle(image, (cx, cy), radius, (117, 128, 137), -1)
        side = radius * 3.2
        admin = index == 0 and elapsed > 2
        tracks.append({"id": index + 1, "box": [cx - side / 2, cy - side * 0.53, cx + side / 2, cy + side * 0.47], "role": "ADMIN" if admin else None, "name": "ADMIN" if admin else None, "age": elapsed, "missing": 0, "changed_at": now - elapsed + 2 if admin else 0, "face": True, "verified": False})
    return image, tracks


def create_app(feed):
    @asynccontextmanager
    async def lifespan(app):
        feed.start()
        yield
        feed.stop.set()
        if feed.thread is not None:
            await asyncio.to_thread(feed.thread.join, 15)

    app = FastAPI(lifespan=lifespan)

    @app.get("/")
    def index():
        return FileResponse(ROOT / "web" / "index.html")

    @app.get("/api/frame")
    async def frame(after: int = 0):
        deadline = time.monotonic() + 0.5
        while feed.sequence <= after and not feed.stop.is_set() and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        with feed.lock:
            if feed.frame is not None and feed.sequence > after:
                return JSONResponse(feed.frame, headers={"Cache-Control": "no-store"})
        return JSONResponse({"status": feed.status, "error": feed.error}, headers={"Cache-Control": "no-store"})

    @app.get("/api/status")
    def status():
        return {"status": feed.status, "error": feed.error, "admin_seen": feed.admin_seen, "enrollment": feed.enrollment}

    @app.post("/api/stop")
    def stop(request: Request):
        origin = request.headers.get("origin")
        if origin and origin != str(request.base_url).rstrip("/"):
            return Response(status_code=403)
        feed.stop.set()
        return {"status": "stopping"}

    app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")
    return app
