from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
import os
import time

import cv2
import numpy as np
import onnxruntime as ort
import supervision as sv


MODELS = Path(__file__).resolve().parent / "runtime" / "models"
ARCFACE_POINTS = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)
_DLL_DIRECTORIES = []


def inference_session(path, device):
    if device not in ("auto", "cuda", "cpu"):
        raise ValueError(f"Unknown device: {device}")
    use_cuda = device != "cpu" and "CUDAExecutionProvider" in ort.get_available_providers()
    if device == "cuda" and not use_cuda:
        raise RuntimeError("CUDA provider unavailable; run uv sync --extra mpov")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    providers = ["CPUExecutionProvider"]
    if use_cuda:
        if os.name == "nt" and not _DLL_DIRECTORIES:
            folders = list((Path(ort.__file__).resolve().parent.parent / "nvidia").glob("*/bin"))
            _DLL_DIRECTORIES.extend(os.add_dll_directory(str(folder)) for folder in folders)
            # cuDNN loads extra engines lazily through the process DLL search path.
            os.environ["PATH"] = os.pathsep.join(map(str, folders)) + os.pathsep + os.environ.get("PATH", "")
        ort.preload_dlls(directory="")
        providers.insert(0, ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC", "arena_extend_strategy": "kSameAsRequested"}))
    session = ort.InferenceSession(str(path), options, providers=providers)
    session.disable_fallback()
    if device == "cuda" and "CUDAExecutionProvider" not in session.get_providers():
        raise RuntimeError("CUDA initialization failed; CPU fallback is disabled for --device cuda")
    return session


def align_face(image, landmarks):
    source = np.asarray(landmarks, np.float64).reshape(5, 2)
    target = ARCFACE_POINTS.astype(np.float64)
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    centered = source - source_center
    covariance = (target - target_center).T @ centered / len(source)
    u, singular, vt = np.linalg.svd(covariance)
    signs = np.ones(2)
    if np.linalg.det(u @ vt) < 0:
        signs[-1] = -1
    rotation = u @ np.diag(signs) @ vt
    variance = np.square(centered).sum() / len(source)
    if variance < 1e-8:
        raise ValueError("Degenerate face landmarks")
    scale = np.dot(singular, signs) / variance
    matrix = np.column_stack((scale * rotation, target_center - scale * rotation @ source_center))
    return cv2.warpAffine(image, matrix, (112, 112), flags=cv2.INTER_LINEAR)


class FaceEngine:
    def __init__(self, engine="arcface", threshold=None, device="auto"):
        self.name = engine
        self.threshold = threshold if threshold is not None else (0.5 if engine == "arcface" else 0.4)
        self.detector = cv2.FaceDetectorYN.create(str(MODELS / "face_detection_yunet_2023mar.onnx"), "", (640, 640), 0.8, 0.3, 100)
        if engine == "arcface":
            self.recognizer = inference_session(MODELS / "w600k_r50.onnx", device)
            self.input_name = self.recognizer.get_inputs()[0].name
        else:
            self.recognizer = cv2.FaceRecognizerSF.create(str(MODELS / "face_recognition_sface_2021dec.onnx"), "")
        self.gallery = None
        self.enrollment = {"accepted": 0, "rejected": 0}
        self.embedding_calls = 0

    def detect(self, image):
        height, width = image.shape[:2]
        ratio = min(1.0, 960 / max(height, width))
        reduced = cv2.resize(image, (round(width * ratio), round(height * ratio))) if ratio < 1 else image
        self.detector.setInputSize((reduced.shape[1], reduced.shape[0]))
        _, faces = self.detector.detect(reduced)
        if faces is None:
            return np.empty((0, 15), np.float32)
        faces[:, :14] /= ratio
        return faces

    def embed(self, image, face):
        self.embedding_calls += 1
        if self.name == "arcface":
            aligned = align_face(image, face[4:14])
            blob = cv2.dnn.blobFromImage(aligned, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
            vector = self.recognizer.run(None, {self.input_name: blob})[0].reshape(-1)
        else:
            vector = self.recognizer.feature(self.recognizer.alignCrop(image, face)).reshape(-1)
        return vector / max(float(np.linalg.norm(vector)), 1e-9)

    def enroll(self, directory):
        vectors = []
        for path in sorted(Path(directory).iterdir()):
            if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                self.enrollment["rejected"] += 1
                continue
            faces = self.detect(image)
            if len(faces) != 1 or min(faces[0, 2:4]) < 48:
                self.enrollment["rejected"] += 1
                continue
            vectors.append(self.embed(image, faces[0]))
            self.enrollment["accepted"] += 1
        self.gallery = np.stack(vectors) if vectors else None

    def match(self, vector):
        score = float(np.max(self.gallery @ vector)) if self.gallery is not None else 0.0
        return self.gallery is not None and score >= self.threshold, score


class PersonDetector:
    def __init__(self, device="auto"):
        self.session = inference_session(MODELS / "object_detection_yolox_2022nov.onnx", device)
        self.input_name = self.session.get_inputs()[0].name
        grids, strides = [], []
        for stride in (8, 16, 32):
            y, x = np.mgrid[:640 // stride, :640 // stride]
            grids.append(np.stack((x, y), axis=-1).reshape(-1, 2))
            strides.append(np.full((x.size, 1), stride))
        self.grids = np.concatenate(grids)
        self.strides = np.concatenate(strides)

    def detect(self, image):
        height, width = image.shape[:2]
        ratio = min(640 / width, 640 / height)
        resized = cv2.resize(image, (int(width * ratio), int(height * ratio)))
        padded = np.full((640, 640, 3), 114, np.uint8)
        padded[:resized.shape[0], :resized.shape[1]] = resized
        blob = padded.transpose(2, 0, 1)[None].astype(np.float32)
        output = self.session.run(None, {self.input_name: blob})[0][0]
        scores = output[:, 4] * output[:, 5]
        indices = np.flatnonzero(scores > 0.25)
        if not len(indices):
            return np.empty((0, 4), np.float32), np.empty(0, np.float32)
        centers = (output[indices, :2] + self.grids[indices]) * self.strides[indices]
        sizes = np.exp(output[indices, 2:4]) * self.strides[indices]
        xywh = np.column_stack((centers - sizes / 2, sizes)) / ratio
        keep = np.asarray(cv2.dnn.NMSBoxes(xywh.tolist(), scores[indices].tolist(), 0.25, 0.5)).reshape(-1)
        boxes = xywh[keep].astype(np.float32)
        boxes[:, 2:] += boxes[:, :2]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height)
        return boxes, scores[indices][keep].astype(np.float32)


@dataclass
class IdentityEvidence:
    votes: deque = field(default_factory=lambda: deque(maxlen=5))
    admin: bool = False
    score: float = 0.0
    changed_at: float = 0.0

    def observe(self, matched, score, now):
        previous = self.admin
        self.score = score
        self.votes.append(bool(matched))
        if not matched:
            self.admin = False
        elif len(self.votes) >= 3 and all(list(self.votes)[-3:]):
            self.admin = True
        if previous != self.admin:
            self.changed_at = now


@dataclass
class Track:
    box: np.ndarray
    last_seen: float
    first_seen: float
    evidence: IdentityEvidence = field(default_factory=IdentityEvidence)
    identified_at: float = 0.0
    checked_at: float = -100.0
    face_visible: bool = False


class Tracker:
    def __init__(self, faces, fps=10):
        self.faces = faces
        self.byte_tracker = sv.ByteTrack(track_activation_threshold=0.4, lost_track_buffer=10, minimum_matching_threshold=0.8, frame_rate=fps)
        self.tracks = {}

    def update(self, image, bodies, scores, faces, now=None):
        now = time.monotonic() if now is None else now
        boxes, confidences = list(bodies), list(scores)
        for face in faces:
            x, y, w, h = face[:4]
            center = (x + w / 2, y + h / 2)
            if not any(b[0] <= center[0] <= b[2] and b[1] <= center[1] <= b[1] + (b[3] - b[1]) * 0.6 for b in bodies):
                boxes.append(np.array([x - w * 0.5, y - h * 0.25, x + w * 1.5, y + h * 2.8], np.float32))
                confidences.append(float(face[14]))
        if boxes:
            boxes = np.asarray(boxes, np.float32)
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, image.shape[1])
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, image.shape[0])
            detections = sv.Detections(xyxy=boxes, confidence=np.asarray(confidences, np.float32), class_id=np.zeros(len(boxes), int))
        else:
            detections = sv.Detections.empty()
        detections = self.byte_tracker.update_with_detections(detections)
        used_faces = set()
        track_ids = detections.tracker_id if detections.tracker_id is not None else []
        for body, tid in zip(detections.xyxy, track_ids):
            tid = int(tid)
            candidates = [i for i, f in enumerate(faces) if i not in used_faces and body[0] <= f[0] + f[2] / 2 <= body[2] and body[1] <= f[1] + f[3] / 2 <= body[1] + (body[3] - body[1]) * 0.6]
            face = None
            if candidates:
                chosen = max(candidates, key=lambda i: faces[i, 2] * faces[i, 3])
                used_faces.add(chosen)
                face = faces[chosen]
                x, y, w, h = face[:4]
                side = max(w, h) * 1.6
                center = np.array([x + w / 2, y + h * 0.5])
                target = np.array([center[0] - side / 2, center[1] - side * 0.53, center[0] + side / 2, center[1] + side * 0.47], np.float32)
            else:
                x1, y1, x2, y2 = body
                side = min((x2 - x1) * 0.62, (y2 - y1) * 0.5)
                target = np.array([(x1 + x2 - side) / 2, y1 - side * 0.08, (x1 + x2 + side) / 2, y1 + side * 0.92], np.float32)
            track = self.tracks.get(tid)
            if track is None:
                track = self.tracks[tid] = Track(target, now, now)
            track.box = track.box * 0.25 + target * 0.75
            track.last_seen = now
            track.face_visible = face is not None
            interval = 0.5 if track.evidence.admin else 0.2
            if face is not None and min(face[2:4]) >= 48 and now - track.checked_at >= interval:
                matched, score = self.faces.match(self.faces.embed(image, face))
                track.evidence.observe(matched, score, now)
                track.checked_at = now
                if track.evidence.admin:
                    track.identified_at = now
            # A body track can carry a visual label briefly; Daily requires a fresh face match.
            if track.evidence.admin and now - track.identified_at > 1.5:
                track.evidence.admin = False
                track.evidence.votes.clear()
        result = []
        for tid, track in list(self.tracks.items()):
            missing = now - track.last_seen
            if missing > 0.3:
                del self.tracks[tid]
                continue
            result.append({"id": tid, "box": track.box.tolist(), "role": "ADMIN" if track.evidence.admin else None, "name": "ADMIN" if track.evidence.admin else None, "age": now - track.first_seen, "missing": missing, "changed_at": track.evidence.changed_at, "face": track.face_visible and missing == 0, "verified": track.evidence.admin and track.face_visible and missing == 0 and track.checked_at == now})
        return result
