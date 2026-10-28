import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import face_recognition
import numpy as np

from mpov.vision import FaceEngine


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, default=Path(__file__).resolve().parent / "mpov/runtime/evaluation.json")
    args = parser.parse_args()
    paths = sorted(path for path in (Path(__file__).resolve().parent / "known_faces").iterdir() if path.suffix.lower() in (".jpg", ".jpeg", ".png"))
    results = {"scope": "Leave-one-photo-out genuine comparisons from the existing local ADMIN gallery. No impostor subjects, temporal footage or human acceptance. Not a general accuracy estimate.", "images": len(paths), "engines": {}}
    for name in ("dlib", "sface", "arcface"):
        engine = FaceEngine(name) if name != "dlib" else None
        vectors, records, timings = [], [], []
        for index, path in enumerate(paths):
            image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            height, width = image.shape[:2]
            scale = min(1, 1280 / max(width, height))
            image = cv2.resize(image, (round(width * scale), round(height * scale)))
            began = time.perf_counter()
            if engine is not None:
                faces = engine.detect(image)
                vector = engine.embed(image, faces[0]) if len(faces) == 1 else None
            else:
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                reduced = cv2.resize(rgb, (0, 0), fx=0.25, fy=0.25)
                boxes = [tuple(coordinate * 4 for coordinate in box) for box in face_recognition.face_locations(reduced, model="hog")]
                encodings = face_recognition.face_encodings(rgb, known_face_locations=boxes)
                vector = encodings[0] if len(encodings) == 1 else None
            timings.append((time.perf_counter() - began) * 1000)
            records.append({"sample": index + 1, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "detected": vector is not None})
            vectors.append(vector)
        for index, vector in enumerate(vectors):
            gallery = [other for j, other in enumerate(vectors) if j != index and other is not None]
            records[index]["matched"] = False
            if vector is None or not gallery:
                continue
            if engine is None:
                score = float(np.min(np.linalg.norm(np.asarray(gallery) - vector, axis=1)))
                matched = score <= 0.5
            else:
                score = float(np.max(np.asarray(gallery) @ vector))
                matched = score >= engine.threshold
            records[index].update(score=score, matched=bool(matched))
        results["engines"][name] = {"detected": sum(r["detected"] for r in records), "matched": sum(r["matched"] for r in records), "threshold": engine.threshold if engine else 0.5, "metric": "cosine_similarity" if engine else "euclidean_distance", "median_detection_embedding_ms": float(np.median(timings)), "samples": records}
        print(name, json.dumps({key: value for key, value in results["engines"][name].items() if key != "samples"}), flush=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(results, indent=2), encoding="utf-8")
