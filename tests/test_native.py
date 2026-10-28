from pathlib import Path
from collections import deque
import sys
import threading
import time
import types
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mpov.pipeline import Frame, LatestFrame, NativePipeline
from mpov.vision import inference_session


class PipelineTests(unittest.TestCase):
    def test_frame_slot_overwrites_instead_of_building_a_queue(self):
        slot = LatestFrame()
        image = np.zeros((8, 8, 3), np.uint8)
        for sequence in range(1, 1001):
            slot.publish(Frame(sequence, image, time.perf_counter()))
        self.assertEqual(slot.after(0, timeout=0).sequence, 1000)
        self.assertIsNone(slot.after(1000, timeout=0))

    def test_slow_inference_does_not_block_capture(self):
        released = threading.Event()

        class Camera:
            def __init__(self, *args):
                self.count = 0

            def isOpened(self):
                return True

            def get(self, key):
                return 60

            def read(self):
                self.count += 1
                return self.count <= 100, np.zeros((32, 32, 3), np.uint8)

            def release(self):
                released.set()

        def detect(image):
            time.sleep(delay)
            return np.empty((0, 15), np.float32)

        session = types.SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
        faces = types.SimpleNamespace(enroll=lambda folder: None, embedding_calls=0, enrollment={}, recognizer=session, detect=detect)
        bodies = types.SimpleNamespace(session=session, detect=lambda image: (np.empty((0, 4), np.float32), np.empty(0)))
        for delay in (0.08, 0.4):
            with self.subTest(inference_delay=delay):
                evidence = types.SimpleNamespace(admin=True, votes=deque([True] * 3))
                tracker = types.SimpleNamespace(update=lambda *args, **kwargs: [{"role": "ADMIN", "verified": True}], tracks={1: types.SimpleNamespace(evidence=evidence)})
                pipeline = NativePipeline(source="fixture.avi", device="cpu", inference_hz=60)
                with patch("mpov.pipeline.cv2.VideoCapture", Camera), patch("mpov.vision.FaceEngine", return_value=faces), patch("mpov.vision.PersonDetector", return_value=bodies), patch("mpov.vision.Tracker", return_value=tracker):
                    pipeline.start()
                    try:
                        deadline = time.perf_counter() + 3
                        while pipeline.captured < 40 and time.perf_counter() < deadline:
                            time.sleep(0.01)
                        self.assertGreaterEqual(pipeline.captured, 40)
                        self.assertLess(pipeline.analyzed, pipeline.captured / 2)
                        self.assertIsNone(pipeline.error)
                        self.assertEqual(pipeline.admin_seen, delay < 0.35)
                    finally:
                        pipeline.close()
                self.assertTrue(released.is_set())
                self.assertTrue(all(not thread.is_alive() for thread in pipeline.threads))

    def test_requested_cuda_cannot_silently_use_cpu(self):
        with patch("mpov.vision.ort.get_available_providers", return_value=["CPUExecutionProvider"]):
            with self.assertRaisesRegex(RuntimeError, "CUDA provider unavailable"):
                inference_session("not-loaded.onnx", "cuda")

    def test_cpu_mode_does_not_preload_cuda(self):
        session = types.SimpleNamespace(disable_fallback=lambda: None)
        with patch("mpov.vision.ort.InferenceSession", return_value=session) as create, patch("mpov.vision.ort.preload_dlls") as preload:
            self.assertIs(inference_session("fixture.onnx", "cpu"), session)
            self.assertEqual(create.call_args.kwargs["providers"], ["CPUExecutionProvider"])
            preload.assert_not_called()


class NativeWindowTests(unittest.TestCase):
    def test_native_keys_and_close_release_pipeline(self):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QApplication
        from mpov.native import CameraWindow

        app = QApplication.instance() or QApplication([])
        pipeline = NativePipeline(demo=True)
        window = CameraWindow(pipeline)
        window.resize(640, 480)
        window.show()
        QTest.qWait(100)
        if sys.platform == "win32":
            import ctypes
            get_style = ctypes.windll.user32.GetWindowLongW
            get_style.argtypes = [ctypes.c_void_p, ctypes.c_int]
            get_style.restype = ctypes.c_long
            self.assertTrue(get_style(int(window.winId()), -20) & 0x8)
        QTest.keyClick(window, Qt.Key.Key_X)
        self.assertFalse(window.effect)
        QTest.keyClick(window, Qt.Key.Key_H)
        self.assertTrue(window.show_metrics)
        QTest.keyClick(window, Qt.Key.Key_F)
        self.assertTrue(window.isFullScreen())
        QTest.keyClick(window, Qt.Key.Key_F)
        self.assertFalse(window.isFullScreen())
        QTest.qWait(30)
        if sys.platform == "win32":
            self.assertTrue(get_style(int(window.winId()), -20) & 0x8)
        QTest.keyClick(window, Qt.Key.Key_Q)
        self.assertFalse(window.isVisible())
        self.assertTrue(pipeline.stop.is_set())
        app.processEvents()


if __name__ == "__main__":
    unittest.main()
