# Prompt-driven object mask tracker

Python 3.11, OpenCV core, and NumPy implementation for Level 3. No OpenCV-contrib tracker is required. The VLM grounding call runs on one daemon worker; a one-item queue replaces stale pending work, so slow API calls never block `process_frame`.

## Setup

From the repository root:

```powershell
py -m pip install -r candidate/vision/requirements.txt
Copy-Item candidate/vision/.env.example candidate/vision/.env
```

Set the evaluator's API credentials in `candidate/vision/.env` or the process environment:

```text
VISION_API_URL=https://api.openai.com/v1
VISION_API_KEY=YOUR_KEY
VISION_MODEL=gpt-4o-mini
VISION_API_FORMAT=openai
```

For Gemini REST, set a Gemini `VISION_API_URL`, `VISION_API_KEY`, `VISION_MODEL`, and optionally `VISION_API_FORMAT=gemini`. The format is inferred from a Gemini/Google URL when `VISION_API_FORMAT` is empty. The project `.gitignore` excludes `candidate/vision/.env` and `candidate/vision/out/`; `.env.example` contains no key.

## Copy-paste demo commands

The evaluator can substitute a new prompt and input without editing code.

**Video file with the live API** (after configuring `.env`):

```powershell
py -m candidate.vision.runner --video path\to\clip.mp4 --prompt "the red mug near the left edge" --grounder api --no-display --out candidate/vision/out
```

**Webcam**:

```powershell
py -m candidate.vision.runner --live 0 --prompt "the green object" --grounder api
```

**Frame directory** (sorted image files are treated as a stream):

```powershell
py -m candidate.vision.runner --live path\to\frames --prompt "the blue wrench" --grounder api --no-display
```

**Offline mock mode** (the built-in mock recognizes red, orange, yellow, green, or blue prompts):

```powershell
py -m candidate.vision.synthetic --write-video candidate\vision\sample.mp4
py -m candidate.vision.runner --video candidate\vision\sample.mp4 --prompt "the large green target" --grounder mock --no-display
```

OpenCV `VideoCapture` is also used for numeric webcam IDs and supported HTTP/MJPEG, RTSP, TCP, or UDP stream URLs:

```powershell
py -m candidate.vision.runner --live "http://127.0.0.1:8080/video" --prompt "the red object" --grounder api --no-display
```

Use `--scale 0.75` to resize working frames and `--max-fps 20` to cap sampling. `--max-fps 0` disables throttling. API mode is selected by default when `VISION_API_KEY` is set; otherwise offline mock mode is selected. `--mock-json response.json` makes the mock adapter consume a saved or pasted grounding JSON response.

## Architecture and output

`grounder.py` provides `VisionGrounder` (OpenAI-compatible Chat Completions data URL or Gemini `generateContent`) and `MockGrounder`. Both expose `submit(frame, description)` and `poll()`; polling returns the newest result and its age. Frames are downscaled and JPEG-encoded inside the worker. HTTP errors, malformed model output, timeouts, and 429 responses become `found=false` results; rate limits are retried with bounded backoff.

`segmenter_tracker.py` seeds GrabCut from the grounded ROI at reacquisition. It then builds an HSV histogram from the resulting foreground mask, back-projects inside a motion-limited search region, thresholds, applies morphological open/close, and chooses a connected component using overlap, area consistency, and displacement gates. The VLM box is only an initialization cue: centroid, tight bounding box, orientation, and area are measured from the cleaned binary mask. On repeated misses the tracker clears its mask and reports `LOST` with `area_px=0`; it does not draw a predicted mask while lost. `process_frame(frame, timestamp_seconds, description)` is shared by every input mode.

The default output directory is `candidate/vision/out/`:

- `tracks.jsonl`: per sampled frame, `frame_idx`, `timestamp_ms`, `status`, `centroid_px`, `centroid_norm`, `bbox` (tight pixel `[x,y,w,h]`), `bbox_norm`, `orientation_deg`, `area_px`, `area_pct`, `displacement_px`, `velocity_px_s`, `fps_instant`, and `vlm_sync_age_ms`.
- `annotated.mp4` for file/directory input, with semi-transparent mask, contour, centroid crosshair, principal-axis arrow, state badge, and FPS. Camera/stream mode displays a preview unless `--no-display` is set.

Orientation is the principal-axis direction in image coordinates: zero points right, positive angles rotate toward image-down (clockwise on screen), with the undirected axis wrapped to `[-90°, 90°)`. `centroid_px` and `area_px` are raw mask measurements; `centroid_smooth_px` is an additional EMA display metric and does not replace measured geometry.

## Tests and benchmark

From the repository root:

```powershell
py -m candidate.vision.tests
py -m candidate.vision.bench --frames 240
```

Tests generate a noisy 640x480 clip with a moving rotated green target, a smaller same-color distractor, and an absent/occluded interval. They check `LOST -> REACQUIRING -> TRACKING`, empty masks while absent, centroid/area/orientation of rotated ellipses, both API wire formats, malformed responses, a 429 retry, and that a deliberately slow local mock HTTP endpoint does not block the frame loop. The benchmark measures only local per-frame processing time while the mock grounder runs on its background worker; it reports average FPS, average latency, p95 latency, and PASS/FAIL against 15 FPS.

No real VLM API key was available. API request construction and response handling are tested against a local mock HTTP server; live provider behavior remains unverified.

## Limitations

Color back-projection can confuse similar-colored distractors, especially when one enters the motion-limited search ROI. Uniform-color objects without contrast, very small objects, fast motion beyond the displacement gate, abrupt lighting changes, severe blur, and objects whose appearance does not match simple offline color keywords can cause `REACQUIRING` or `LOST`. The API can ground semantic objects, but final mask quality still depends on local color/appearance segmentation. OpenCV stream support depends on the installed video backend; WebSocket payload protocols need an adapter if they do not expose a VideoCapture-compatible stream.
