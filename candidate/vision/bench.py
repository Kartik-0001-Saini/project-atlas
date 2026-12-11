"""Sustained 640x480 CPU benchmark with a background mock-grounder worker.

Run from repository root: python -m candidate.vision.bench --frames 240
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from candidate.vision.grounder import MockGrounder
from candidate.vision.segmenter_tracker import SegmenterTracker
from candidate.vision.synthetic import synthetic_frame


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=240)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--source-fps", type=float, default=30.0)
    args = parser.parse_args(argv)
    if args.frames < 30:
        parser.error("--frames must be at least 30 for a sustained run")
    tracker = SegmenterTracker(MockGrounder(), keyframe_interval=12, lost_request_interval=4)
    latencies = []
    try:
        seed_frame = synthetic_frame(20, args.width, args.height)
        tracker.process_frame(seed_frame, 0.0, "large green target")
        deadline = time.monotonic() + 3.0
        while tracker.grounder.poll() is None and time.monotonic() < deadline:
            time.sleep(0.005)
        # Consume the initial grounding and warm up mask tracking before timing.
        tracker.process_frame(seed_frame, 1 / 30.0, "large green target")
        for warm_idx in range(21, 31):
            tracker.process_frame(synthetic_frame(warm_idx, args.width, args.height), (warm_idx - 19) / 30.0, "large green target")
        if tracker.status != "TRACKING":
            raise RuntimeError("mock grounder did not establish a track before timing")

        frames = [synthetic_frame((31 + i) % 76, args.width, args.height) for i in range(args.frames)]
        tracking_frames = 0
        wall_start = time.perf_counter()
        for index, frame in enumerate(frames):
            frame_start = time.perf_counter()
            result = tracker.process_frame(frame, (index + 12) / max(1.0, args.source_fps), "large green target")
            elapsed = time.perf_counter() - frame_start
            latencies.append(elapsed * 1000.0)
            tracking_frames += result["status"] == "TRACKING"
            remaining = 1.0 / max(1.0, args.source_fps) - elapsed
            if remaining > 0:
                time.sleep(remaining)
        wall_s = max(1e-9, time.perf_counter() - wall_start)
    finally:
        tracker.close()
    values = np.asarray(latencies, dtype=np.float64)
    fps = len(latencies) / wall_s
    report = {
        "frames": len(latencies),
        "resolution": [args.width, args.height],
        "grounder": "MockGrounder on background worker thread",
        "source_fps": args.source_fps,
        "wall_time_s": round(wall_s, 4),
        "average_fps": round(fps, 2),
        "average_frame_latency_ms": round(float(values.mean()), 3),
        "p95_frame_latency_ms": round(float(np.percentile(values, 95)), 3),
        "tracking_frames": int(tracking_frames),
        "tracking_frame_pct": round(100.0 * tracking_frames / len(latencies), 1),
        "threshold_fps": 15.0,
        "result": "PASS" if fps >= 15.0 and tracking_frames >= len(latencies) * 0.50 else "FAIL",
    }
    print(json.dumps(report, indent=2))
    return 0 if fps >= 15.0 and tracking_frames >= len(latencies) * 0.50 else 1


if __name__ == "__main__":
    raise SystemExit(main())
