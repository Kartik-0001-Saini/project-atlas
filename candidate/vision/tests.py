"""CPU-only pipeline, mask-geometry, and local mock-HTTP tests.

Run from repository root: python -m candidate.vision.tests
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from candidate.vision.grounder import MockGrounder, VisionGrounder
from candidate.vision.runner import run as run_cli
from candidate.vision.segmenter_tracker import SegmenterTracker, mask_geometry
from candidate.vision.synthetic import synthetic_frame, synthetic_sequence


class GeometryTests(unittest.TestCase):
    def test_rotated_ellipse_geometry(self):
        cases = [(0, 12), (25, 18), (-40, 30), (70, 42)]
        for angle, index in cases:
            mask = np.zeros((320, 420), np.uint8)
            center = (183, 147)
            axes = (72, 31)
            cv2.ellipse(mask, center, axes, angle, 0, 360, 255, -1, cv2.LINE_8)
            metrics = mask_geometry(mask)
            self.assertLessEqual(abs(metrics["centroid_px"][0] - center[0]), 0.6)
            self.assertLessEqual(abs(metrics["centroid_px"][1] - center[1]), 0.6)
            analytic_area = np.pi * axes[0] * axes[1]
            self.assertLess(abs(metrics["area_px"] - analytic_area) / analytic_area, 0.025)
            error = abs((metrics["orientation_deg"] - angle + 90) % 180 - 90)
            self.assertLessEqual(error, 2.5, msg=f"angle={angle}, measured={metrics['orientation_deg']}")


class TrackerTests(unittest.TestCase):
    def test_lost_reacquiring_tracking_and_absence(self):
        grounder = MockGrounder()
        tracker = SegmenterTracker(grounder, keyframe_interval=8, lost_request_interval=3)
        outputs = []
        try:
            for frame, timestamp in synthetic_sequence(76):
                outputs.append(tracker.process_frame(frame, timestamp, "the large green target"))
                time.sleep(0.003)
        finally:
            tracker.close()
        statuses = [o["status"] for o in outputs]
        self.assertIn("LOST", statuses)
        try:
            reacq = statuses.index("REACQUIRING")
            track = statuses.index("TRACKING", reacq)
        except ValueError as exc:
            self.fail(f"expected LOST -> REACQUIRING -> TRACKING sequence, got {statuses}")
        first_tracking = statuses.index("TRACKING")
        self.assertLess(statuses.index("LOST"), reacq)
        self.assertGreater(track, reacq)
        # Target is absent during frames 36..43; allow the configured short grace period.
        for output in outputs[40:44]:
            self.assertEqual(output["status"], "LOST")
            self.assertEqual(output["area_px"], 0)
            self.assertEqual(int(cv2.countNonZero(output["mask"])), 0)
        self.assertGreater(first_tracking, 0)
        self.assertTrue(any(o["area_px"] > 0 for o in outputs[10:36]))
        self.assertTrue(any(o["area_px"] > 0 for o in outputs[44:]))
        tracked = next(o for o in outputs if o["status"] == "TRACKING")
        self.assertLess(tracked["area_px"], tracked["bbox"][2] * tracked["bbox"][3],
                        "mask should represent segmented pixels rather than a filled grounding rectangle")

    def test_video_cli_uses_same_frame_api(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            video_path = root / "synthetic.mp4"
            writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (640, 480))
            self.assertTrue(writer.isOpened(), "mp4v writer unavailable")
            for frame, _ in synthetic_sequence(52):
                writer.write(frame)
            writer.release()
            out = root / "out"
            code = run_cli(["--video", str(video_path), "--prompt", "large green target", "--grounder", "mock",
                            "--out", str(out), "--max-fps", "0", "--no-display"])
            self.assertEqual(code, 0)
            rows = [json.loads(line) for line in (out / "tracks.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertGreaterEqual(len(rows), 45)
            self.assertTrue(any(row["status"] == "TRACKING" for row in rows))
            self.assertTrue((out / "annotated.mp4").exists())


class _MockHandler(BaseHTTPRequestHandler):
    mode = "openai"
    delay = 0.0
    hit_count = 0
    records: list[dict] = []

    def log_message(self, *_args):
        return

    def do_POST(self):
        type(self).hit_count += 1
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
        type(self).records.append({"path": self.path, "body": body, "auth": self.headers.get("Authorization")})
        if type(self).mode == "slow":
            time.sleep(type(self).delay)
        if type(self).mode == "429" and type(self).hit_count == 1:
            self.send_response(429)
            self.send_header("Retry-After", "0.01")
            self.end_headers()
            return
        if type(self).mode == "malformed":
            text = "not json at all"
        else:
            text = '{"found":true,"bbox":[0.2,0.3,0.25,0.2],"confidence":0.91,"reason":"mock server"}'
        if type(self).mode == "gemini":
            payload = {"candidates": [{"content": {"parts": [{"text": text}]}}]}
        else:
            payload = {"choices": [{"message": {"content": text}}]}
        encoded = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        try:
            self.wfile.write(encoded)
        except (BrokenPipeError, ConnectionResetError):
            pass


class GrounderApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
        cls.server_thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.server_thread.start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.server_thread.join(timeout=1.0)

    def setUp(self):
        _MockHandler.hit_count = 0
        _MockHandler.records = []
        _MockHandler.delay = 0.0

    def _poll(self, grounder, timeout=2.5):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            result = grounder.poll()
            if result is not None and result.get("request_id", 0) > 0:
                return result
            time.sleep(0.005)
        self.fail("grounder did not return within test timeout")

    def _grounder(self, mode, **extra):
        env = {"VISION_API_URL": self.url, "VISION_API_KEY": "mock-key-do-not-log", "VISION_MODEL": "mock-model", "VISION_API_FORMAT": mode}
        env.update(extra)
        return patch.dict(os.environ, env)

    def test_openai_style_and_jpeg_data_url(self):
        _MockHandler.mode = "openai"
        with self._grounder("openai"):
            grounder = VisionGrounder(timeout_s=1.0)
            try:
                grounder.submit(synthetic_frame(18), "the green target")
                result = self._poll(grounder)
            finally:
                grounder.close()
        self.assertTrue(result["found"])
        record = _MockHandler.records[0]
        self.assertEqual(record["auth"], "Bearer mock-key-do-not-log")
        self.assertTrue(record["body"]["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))

    def test_gemini_rest_payload(self):
        _MockHandler.mode = "gemini"
        with self._grounder("gemini", VISION_API_URL=self.url + "/v1beta"):
            grounder = VisionGrounder(timeout_s=1.0)
            try:
                grounder.submit(synthetic_frame(20), "green target")
                result = self._poll(grounder)
            finally:
                grounder.close()
        self.assertTrue(result["found"])
        record = _MockHandler.records[0]
        self.assertIn("models/mock-model:generateContent", record["path"])
        self.assertIn("key=mock-key-do-not-log", record["path"])
        self.assertIn("inline_data", record["body"]["contents"][0]["parts"][1])

    def test_slow_api_does_not_block_frame_loop_and_429_retries(self):
        _MockHandler.mode = "slow"
        _MockHandler.delay = 0.45
        with self._grounder("openai"):
            grounder = VisionGrounder(timeout_s=1.5)
            tracker = SegmenterTracker(grounder)
            try:
                frame = synthetic_frame(20)
                started = time.perf_counter()
                for idx in range(24):
                    tracker.process_frame(frame, idx / 30.0, "green target")
                elapsed = time.perf_counter() - started
            finally:
                tracker.close()
        self.assertLess(elapsed, 0.45, f"frame loop took {elapsed:.3f}s and appears to block on API")

        _MockHandler.mode = "429"
        with self._grounder("openai"):
            grounder = VisionGrounder(timeout_s=1.0, max_retries=1)
            try:
                grounder.submit(synthetic_frame(21), "green target")
                result = self._poll(grounder)
            finally:
                grounder.close()
        self.assertTrue(result["found"])
        self.assertEqual(_MockHandler.hit_count, 2)

    def test_malformed_model_response_becomes_not_found(self):
        _MockHandler.mode = "malformed"
        with self._grounder("openai"):
            grounder = VisionGrounder(timeout_s=1.0)
            try:
                grounder.submit(synthetic_frame(24), "green target")
                result = self._poll(grounder)
            finally:
                grounder.close()
        self.assertFalse(result["found"])
        self.assertIsNone(result["bbox"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
