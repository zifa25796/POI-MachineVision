import os
from pathlib import Path
import runpy
import sys
import types
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mpov.app import Feed, demo_frame
from mpov.vision import ARCFACE_POINTS, IdentityEvidence, Tracker, align_face


class IdentityTests(unittest.TestCase):
    def test_confirmation_rejection_and_reconfirmation(self):
        evidence = IdentityEvidence()
        for moment in (1, 2):
            evidence.observe(True, 0.7, moment)
            self.assertFalse(evidence.admin)
        evidence.observe(True, 0.7, 3)
        self.assertTrue(evidence.admin)
        evidence.observe(False, 0.2, 4)
        self.assertFalse(evidence.admin)
        for moment in (5, 6):
            evidence.observe(True, 0.7, moment)
            self.assertFalse(evidence.admin)
        evidence.observe(True, 0.7, 7)
        self.assertTrue(evidence.admin)

    def test_alignment_recovers_scaled_translated_image(self):
        original = np.indices((112, 112)).sum(axis=0).astype(np.uint8)
        original = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)
        transformed = cv2.warpAffine(original, np.array([[2, 0, 20], [0, 2, 30]], np.float32), (280, 280))
        aligned = align_face(transformed, ARCFACE_POINTS * 2 + [20, 30])
        self.assertLess(np.abs(aligned[5:-5, 5:-5].astype(float) - original[5:-5, 5:-5]).mean(), 0.1)

    def test_degenerate_landmarks_fail(self):
        with self.assertRaises(ValueError):
            align_face(np.zeros((112, 112, 3), np.uint8), np.zeros((5, 2)))

    def test_tracking_body_retains_label_but_never_verifies_without_face(self):
        engine = types.SimpleNamespace(embed=lambda image, face: np.ones(2), match=lambda vector: (True, 0.8))
        tracker = Tracker(engine)
        image = np.zeros((500, 500, 3), np.uint8)
        body = np.array([[50, 30, 250, 450]], np.float32)
        face = np.array([[105, 55, 80, 90, 120, 80, 165, 80, 145, 100, 125, 120, 160, 120, 0.99]], np.float32)
        tracks = []
        for moment in (10, 10.3, 10.6):
            tracks = tracker.update(image, body, np.array([0.99]), face, now=moment)
        self.assertTrue(tracks[0]["verified"])
        tracks = tracker.update(image, body, np.array([0.99]), np.empty((0, 15), np.float32), now=11.1)
        self.assertEqual(tracks[0]["role"], "ADMIN")
        self.assertFalse(tracks[0]["verified"])
        tracks = tracker.update(image, body, np.array([0.99]), np.empty((0, 15), np.float32), now=12.6)
        self.assertIsNone(tracks[0]["role"])

    def test_empty_scene_and_lost_track_expire(self):
        engine = types.SimpleNamespace(embed=lambda image, face: np.ones(2), match=lambda vector: (True, 0.8))
        tracker = Tracker(engine)
        image = np.zeros((500, 500, 3), np.uint8)
        empty = np.empty((0, 4), np.float32)
        faces = np.empty((0, 15), np.float32)
        self.assertEqual(tracker.update(image, empty, np.empty(0), faces, now=10), [])
        body = np.array([[50, 30, 250, 450]], np.float32)
        for moment in (10.1, 10.2, 10.3):
            tracker.update(image, body, np.array([0.99]), faces, now=moment)
        self.assertEqual(tracker.update(image, empty, np.empty(0), faces, now=10.7), [])

    def test_demo_never_confirms_daily_identity(self):
        feed = Feed(demo=True, duration=0.1, on_admin=lambda: self.fail("Demo confirmed a real identity"))
        feed.run()
        self.assertEqual(feed.status, "stopped")
        self.assertFalse(feed.admin_seen)
        _, tracks = demo_frame(5, 10)
        self.assertEqual(tracks[0]["role"], "ADMIN")
        self.assertFalse(tracks[0]["verified"])


class RunnerProtocolTests(unittest.TestCase):
    def test_both_backends_preserve_stdout_protocol(self):
        runner = str(Path(__file__).resolve().parents[1] / "hud_scan_runner.py")
        for backend in (None, "legacy", "mpov"):
            with self.subTest(backend=backend):
                def scan(**kwargs):
                    kwargs["on_admin"]()
                    return True
                legacy = Mock(side_effect=scan)
                native = Mock(side_effect=scan)
                modules = {"machine_vision": types.SimpleNamespace(run_hud_scan=legacy), "mpov_view": types.SimpleNamespace(run=native)}
                environment = {"POI_CAMERA_VIEW": backend} if backend else {}
                with patch.dict(sys.modules, modules), patch.dict(os.environ, environment, clear=True), patch.object(sys, "argv", [runner, "0.1"]), patch("builtins.print") as output:
                    runpy.run_path(runner, run_name="__main__")
                self.assertEqual([call.args[0] for call in output.call_args_list], ["ADMIN_FIRST", "ADMIN"])
                self.assertEqual(native.call_count, int(backend != "legacy"))
                self.assertEqual(legacy.call_count, int(backend == "legacy"))


if __name__ == "__main__":
    unittest.main()
