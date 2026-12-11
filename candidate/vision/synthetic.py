"""Deterministic synthetic cluttered scene used by the tests and CPU benchmark."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def synthetic_frame(index: int, width: int = 640, height: int = 480) -> np.ndarray:
    rng = np.random.default_rng(index + 7001)
    noise = rng.normal(0, 8, (height, width, 3)).astype(np.int16)
    background = np.empty((height, width, 3), dtype=np.int16)
    background[:] = (68, 72, 78)
    frame = np.clip(background + noise, 0, 255).astype(np.uint8)
    # Clutter and a green distractor smaller than the described target.
    cv2.rectangle(frame, (30, 65), (160, 92), (90, 82, 70), -1)
    cv2.circle(frame, (540, 140), 9, (30, 210, 40), -1)
    cv2.rectangle(frame, (420, 320), (600, 345), (80, 88, 96), -1)
    # Target absent initially and fully occluded/absent in frames 36..43.
    if 10 <= index < 36 or index >= 44:
        progress = index - 10 if index < 36 else index - 18
        cx = int(90 + progress * 7)
        cy = int(246 + 30 * np.sin(progress / 8.0))
        angle = float((progress * 3) % 28 - 14)
        rect = ((cx, cy), (48, 34), angle)
        points = cv2.boxPoints(rect).astype(np.int32)
        cv2.fillConvexPoly(frame, points, (35, 220, 45), lineType=cv2.LINE_AA)
        # A few same-color speckles exercise morphology.
        for k in range(6):
            px = int(cx + rng.integers(-32, 33))
            py = int(cy + rng.integers(-24, 25))
            if not (0 <= px < width and 0 <= py < height):
                continue
            if cv2.pointPolygonTest(points, (float(px), float(py)), False) < 0:
                frame[py, px] = (35, 220, 45)
    return frame


def synthetic_sequence(count: int = 80, fps: float = 30.0, width: int = 640, height: int = 480):
    for index in range(count):
        yield synthetic_frame(index, width, height), index / fps


def write_synthetic_video(path: str | Path, count: int = 76, fps: float = 30.0) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 480))
    if not writer.isOpened():
        raise RuntimeError("OpenCV mp4v writer is unavailable")
    try:
        for index in range(count):
            writer.write(synthetic_frame(index))
    finally:
        writer.release()
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-video", required=True)
    parser.add_argument("--frames", type=int, default=76)
    parser.add_argument("--fps", type=float, default=30.0)
    options = parser.parse_args()
    print(write_synthetic_video(options.write_video, options.frames, options.fps))
