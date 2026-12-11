"""CLI runner for video files, frame directories, cameras, and OpenCV stream URLs."""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import cv2

from candidate.vision.grounder import MockGrounder, VisionGrounder, _load_dotenv
from candidate.vision.segmenter_tracker import SegmenterTracker


def _working_frame(frame, scale: float):
    if scale == 1.0:
        return frame
    width = max(1, int(round(frame.shape[1] * scale)))
    height = max(1, int(round(frame.shape[0] * scale)))
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)


def _overlay(frame, result):
    canvas = frame.copy()
    mask = result.get("mask")
    if mask is not None and mask.shape[:2] == frame.shape[:2] and result.get("area_px", 0) > 0:
        tint = canvas.copy()
        tint[mask > 0] = (40, 220, 40)
        canvas = cv2.addWeighted(canvas, 0.62, tint, 0.38, 0)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, (30, 255, 30), 2)
        c = result.get("centroid_px")
        if c:
            center = (int(round(c[0])), int(round(c[1])))
            cv2.drawMarker(canvas, center, (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
            angle = result.get("orientation_deg")
            if angle is not None:
                length = max(20, int(round((result.get("bbox") or [0, 0, 0, 0])[2] * 0.55)))
                theta = angle * 3.141592653589793 / 180.0
                end = (int(center[0] + length * math.cos(theta)), int(center[1] + length * math.sin(theta)))
                cv2.arrowedLine(canvas, center, end, (255, 70, 20), 2, tipLength=0.22)
    status = result.get("status", "LOST")
    color = {"TRACKING": (40, 210, 40), "REACQUIRING": (0, 180, 255), "LOST": (20, 20, 230)}.get(status, (255, 255, 255))
    cv2.rectangle(canvas, (8, 8), (240, 58), (15, 15, 15), -1)
    cv2.putText(canvas, f"{status}  {result.get('fps_instant', 0):.1f} FPS", (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2, cv2.LINE_AA)
    return canvas


def _frames_from_directory(directory: Path):
    valid = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    for path in sorted(p for p in directory.iterdir() if p.suffix.lower() in valid):
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is not None:
            yield frame


def _open_live(source: str):
    path = Path(source)
    if path.is_dir():
        return "frames", _frames_from_directory(path), 30.0
    if source.isdigit():
        capture = cv2.VideoCapture(int(source))
    else:
        # OpenCV/FFmpeg backends accept HTTP MJPEG, RTSP, TCP, and UDP URLs
        # when supported by the installed OpenCV build.
        capture = cv2.VideoCapture(source)
    return "capture", capture, capture.get(cv2.CAP_PROP_FPS) or 30.0


def run(args=None):
    _load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--video", help="Video file path")
    inputs.add_argument("--live", help="Camera index, frame directory, or OpenCV stream URL")
    parser.add_argument("--prompt", required=True, help="Plain-English target description")
    parser.add_argument("--grounder", choices=("mock", "api"), default=None)
    parser.add_argument("--mock-json", help="File containing a grounding JSON response")
    parser.add_argument("--out", default="candidate/vision/out")
    parser.add_argument("--max-fps", type=float, default=30.0)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--no-display", action="store_true")
    parsed = parser.parse_args(args)
    if parsed.scale <= 0 or parsed.max_fps < 0:
        parser.error("--scale must be >0 and --max-fps must be >=0")

    mode = parsed.grounder or ("api" if os.getenv("VISION_API_KEY") else "mock")
    grounder = VisionGrounder() if mode == "api" else MockGrounder(response_path=parsed.mock_json)
    tracker = SegmenterTracker(grounder)
    out_dir = Path(parsed.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tracks_path = out_dir / "tracks.jsonl"
    writer = None
    capture = None
    display = not parsed.no_display and bool(os.environ.get("DISPLAY") or os.name == "nt")
    fps_source = 30.0
    frames_iter = None
    video_mode = bool(parsed.video)
    try:
        if video_mode:
            capture = cv2.VideoCapture(parsed.video)
            if not capture.isOpened():
                print(f"Unable to open video: {parsed.video}")
                return 2
            fps_source = capture.get(cv2.CAP_PROP_FPS) or 30.0
        else:
            input_kind, source_obj, fps_source = _open_live(parsed.live)
            if input_kind == "frames":
                frames_iter = iter(source_obj)
            else:
                capture = source_obj
                if not capture.isOpened():
                    print("Camera/stream could not be opened; stopping cleanly.")
                    return 2
        frame_idx = 0
        start = time.monotonic()
        with tracks_path.open("w", encoding="utf-8") as tracks:
            while True:
                loop_start = time.monotonic()
                if frames_iter is not None:
                    frame = next(frames_iter, None)
                    source_ms = frame_idx * 1000.0 / max(1.0, fps_source)
                else:
                    ok, frame = capture.read()
                    if not ok or frame is None:
                        if not video_mode:
                            print("Camera/stream ended or returned a bad frame; stopping cleanly.")
                        break
                    source_ms = capture.get(cv2.CAP_PROP_POS_MSEC) if video_mode else (time.monotonic() - start) * 1000.0
                    if not source_ms:
                        source_ms = frame_idx * 1000.0 / max(1.0, fps_source)
                if frame is None:
                    break
                if not hasattr(frame, "ndim") or frame.ndim != 3 or frame.shape[2] != 3:
                    result = tracker.process_frame(frame, source_ms / 1000.0, parsed.prompt)
                    output = {k: v for k, v in result.items() if k != "mask"}
                    output["frame_idx"] = frame_idx
                    tracks.write(json.dumps(output, allow_nan=False) + "\n")
                    frame_idx += 1
                    continue
                work = _working_frame(frame, parsed.scale)
                result = tracker.process_frame(work, source_ms / 1000.0, parsed.prompt)
                frame_idx += 1
                output = {k: v for k, v in result.items() if k != "mask"}
                output["frame_idx"] = frame_idx - 1
                tracks.write(json.dumps(output, allow_nan=False) + "\n")
                annotated = _overlay(work, result)
                if video_mode or frames_iter is not None:
                    if writer is None:
                        h, w = annotated.shape[:2]
                        writer = cv2.VideoWriter(str(out_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), max(1.0, fps_source), (w, h))
                    if writer.isOpened():
                        writer.write(annotated)
                if display:
                    try:
                        cv2.imshow("Prompt-driven mask tracker", annotated)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                    except cv2.error:
                        display = False
                if parsed.max_fps > 0:
                    remaining = 1.0 / parsed.max_fps - (time.monotonic() - loop_start)
                    if remaining > 0:
                        time.sleep(remaining)
        print(f"Processed {frame_idx} frames; tracks={tracks_path}")
        if writer is not None and not writer.isOpened():
            print("Warning: OpenCV could not create annotated.mp4 with mp4v.")
        return 0
    except KeyboardInterrupt:
        print("Stopped by user.")
        return 0
    except Exception as exc:
        print(f"Runner recovered from input/output error: {type(exc).__name__}: {exc}")
        return 1
    finally:
        tracker.close()
        if capture is not None:
            capture.release()
        if writer is not None:
            writer.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass


if __name__ == "__main__":
    raise SystemExit(run())
