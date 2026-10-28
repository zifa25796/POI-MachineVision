from collections import deque
from dataclasses import dataclass
from pathlib import Path
import threading
import time
import traceback

import cv2
import numpy as np


@dataclass(frozen=True)
class Frame:
    sequence: int
    image: np.ndarray
    captured_at: float


class LatestFrame:
    def __init__(self):
        self.condition = threading.Condition()
        self.frame = None

    def publish(self, frame):
        with self.condition:
            self.frame = frame
            self.condition.notify_all()

    def after(self, sequence, timeout=0.1):
        with self.condition:
            self.condition.wait_for(lambda: self.frame is not None and self.frame.sequence > sequence, timeout)
            return self.frame if self.frame is not None and self.frame.sequence > sequence else None


class NativePipeline:
    def __init__(self, source="0", engine="arcface", device="auto", demo=False, mirror=True, threshold=None, inference_hz=15, camera_mode="smooth"):
        self.source, self.engine, self.device = source, engine, device
        self.demo, self.mirror, self.threshold = demo, mirror, threshold
        self.inference_hz = inference_hz
        self.camera_mode = camera_mode
        self.frames = LatestFrame()
        self.stop = threading.Event()
        self.source_ended = threading.Event()
        self.lock = threading.Lock()
        self.result = None
        self.error = None
        self.status = "initializing"
        self.admin_seen = False
        self.enrollment = None
        self.providers = {}
        self.capture_settings = {}
        self.threads = []
        self.capture_times = deque(maxlen=3000)
        self.inference_times = deque(maxlen=3000)
        self.work_ms = deque(maxlen=3000)
        self.stages = {name: deque(maxlen=3000) for name in ("face_detection", "body_detection", "tracking_embedding")}
        self.analyzed = 0
        self.captured = 0
        self.embedding_calls = 0
        self.started_at = time.perf_counter()
        self.ready_at = None
        self.verified_frames = 0

    def start(self):
        self.started_at = time.perf_counter()
        self.threads = [threading.Thread(target=self.capture, name="mpov-capture", daemon=True)]
        if not self.demo:
            self.threads.append(threading.Thread(target=self.analyze, name="mpov-inference", daemon=True))
        for thread in self.threads:
            thread.start()

    def fail(self, error):
        self.error = f"{type(error).__name__}: {error}"
        self.status = "failed"
        self.stop.set()

    def capture(self):
        camera = None
        try:
            source = int(self.source) if str(self.source).isdigit() else str(self.source)
            if not self.demo:
                camera = cv2.VideoCapture(source, cv2.CAP_DSHOW) if isinstance(source, int) else cv2.VideoCapture(source)
                if not camera.isOpened():
                    raise RuntimeError(f"Cannot open camera/video source: {self.source}")
                if isinstance(source, int):
                    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    width, height = (1280, 720) if self.camera_mode == "detail" else (640, 480)
                    camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                    camera.set(cv2.CAP_PROP_FPS, 30)
                    self.capture_settings = {"mode": self.camera_mode, "width": camera.get(cv2.CAP_PROP_FRAME_WIDTH), "height": camera.get(cv2.CAP_PROP_FRAME_HEIGHT), "reported_fps": camera.get(cv2.CAP_PROP_FPS), "backend": camera.getBackendName()}
            fps = 30 if self.demo or isinstance(source, int) else (camera.get(cv2.CAP_PROP_FPS) or 30)
            deadline = time.perf_counter()
            while not self.stop.is_set():
                if self.demo:
                    from .demo import demo_frame
                    now = time.perf_counter()
                    image, tracks = demo_frame(now - self.started_at, now)
                    with self.lock:
                        self.result = {"source_sequence": self.captured + 1, "captured_at": now, "finished_at": now, "tracks": tracks}
                    self.status = "running"
                    self.ready_at = self.ready_at or now
                else:
                    ok, image = camera.read()
                    now = time.perf_counter()
                    if not ok:
                        if isinstance(source, int):
                            raise RuntimeError("Camera stopped delivering frames")
                        break
                    if self.mirror and isinstance(source, int):
                        image = cv2.flip(image, 1)
                self.captured += 1
                self.capture_times.append(now)
                self.frames.publish(Frame(self.captured, image, now))
                if self.demo or not isinstance(source, int):
                    deadline = max(deadline + 1 / fps, time.perf_counter())
                    self.stop.wait(max(0, deadline - time.perf_counter()))
        except Exception as error:
            # Worker failures must reach the native window and fail timed checks.
            self.fail(error)
            traceback.print_exc()
        finally:
            if camera is not None:
                camera.release()
            self.source_ended.set()

    def analyze(self):
        try:
            from .vision import FaceEngine, PersonDetector, Tracker
            cv2.setNumThreads(2)
            faces = FaceEngine(self.engine, self.threshold, self.device)
            faces.enroll(Path(__file__).resolve().parent.parent / "known_faces")
            faces.embedding_calls = 0
            bodies = PersonDetector(self.device)
            self.enrollment = faces.enrollment
            self.providers = {"face_detection": "OpenCV CPU", "recognition": faces.recognizer.get_providers() if self.engine == "arcface" else ["OpenCV CPU"], "body_detection": bodies.session.get_providers()}
            tracker = Tracker(faces, fps=self.inference_hz)
            sequence = 0
            self.ready_at = time.perf_counter()
            self.status = "running"
            while not self.stop.is_set():
                began = time.perf_counter()
                frame = self.frames.after(sequence)
                if frame is None:
                    if self.source_ended.is_set():
                        break
                    continue
                sequence = frame.sequence
                start = time.perf_counter()
                face_rows = faces.detect(frame.image)
                detected_at = time.perf_counter()
                boxes, scores = bodies.detect(frame.image)
                body_at = time.perf_counter()
                tracks = tracker.update(frame.image, boxes, scores, face_rows, now=time.perf_counter())
                finished = time.perf_counter()
                if finished - frame.captured_at > 0.35:
                    for track in tracker.tracks.values():
                        track.evidence.admin = False
                        track.evidence.votes.clear()
                    for track in tracks:
                        track.update(role=None, name=None, verified=False)
                self.stages["face_detection"].append((detected_at - start) * 1000)
                self.stages["body_detection"].append((body_at - detected_at) * 1000)
                self.stages["tracking_embedding"].append((finished - body_at) * 1000)
                self.work_ms.append((finished - start) * 1000)
                self.inference_times.append(finished)
                self.analyzed += 1
                self.embedding_calls = faces.embedding_calls
                verified = any(track["verified"] for track in tracks)
                self.verified_frames += int(verified)
                self.admin_seen |= verified
                with self.lock:
                    self.result = {"source_sequence": sequence, "captured_at": frame.captured_at, "finished_at": finished, "tracks": tracks}
                self.stop.wait(max(0, 1 / self.inference_hz - (time.perf_counter() - began)))
        except Exception as error:
            self.fail(error)
            traceback.print_exc()

    def close(self):
        self.stop.set()
        for thread in self.threads:
            thread.join(10)
            if thread.is_alive():
                raise RuntimeError(f"Worker did not stop: {thread.name}")
        if self.error is None:
            self.status = "stopped"

    def report(self):
        def rate(values):
            return (len(values) - 1) / (values[-1] - values[0]) if len(values) > 1 and values[-1] > values[0] else 0

        return {"status": self.status, "error": self.error, "demo": self.demo, "device_requested": self.device, "providers": self.providers, "capture_settings": self.capture_settings, "captured_frames": self.captured, "analyzed_frames": self.analyzed, "capture_fps": rate(self.capture_times), "inference_hz": rate(self.inference_times), "embedded_faces": self.embedding_calls, "verified_frames": self.verified_frames, "admin_seen": bool(self.admin_seen), "enrollment": self.enrollment, "startup_seconds": self.ready_at - self.started_at if self.ready_at else None, "inference_work_ms": {"median": float(np.median(self.work_ms)) if self.work_ms else None, "p95": float(np.percentile(self.work_ms, 95)) if self.work_ms else None}, "stages_median_ms": {name: float(np.median(values)) if values else None for name, values in self.stages.items()}}
