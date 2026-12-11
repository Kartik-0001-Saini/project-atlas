"""Asynchronous prompt grounding adapters for OpenAI-compatible and Gemini APIs."""
from __future__ import annotations

import base64
import json
import os
import queue
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _load_dotenv(path: Path | None = None) -> None:
    """Small .env reader; process environment always wins."""
    env_path = path or (Path(__file__).resolve().parent / ".env")
    try:
        lines = env_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip("\"'")
        os.environ.setdefault(key.strip(), value)


def parse_grounding_json(value: str | dict[str, Any]) -> dict[str, Any]:
    """Parse strict grounding JSON, tolerating code fences and wrapper text."""
    try:
        parsed = value if isinstance(value, dict) else json.loads(value)
    except (json.JSONDecodeError, TypeError):
        text = str(value or "").strip()
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
        start, end = text.find("{"), text.rfind("}")
        try:
            parsed = json.loads(text[start:end + 1]) if start >= 0 and end > start else {}
        except json.JSONDecodeError:
            parsed = {}
    if not isinstance(parsed, dict):
        parsed = {}
    if "found" not in parsed and "choices" in parsed:
        return parse_grounding_json(_model_text(parsed, "openai"))
    if "found" not in parsed and "candidates" in parsed:
        return parse_grounding_json(_model_text(parsed, "gemini"))
    found = bool(parsed.get("found", False))
    bbox = parsed.get("bbox")
    if not found or not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return {"found": False, "bbox": None, "confidence": 0.0, "reason": str(parsed.get("reason", "not found or invalid bbox"))}
    try:
        x, y, w, h = (float(v) for v in bbox)
        confidence = float(parsed.get("confidence", 0.0))
    except (TypeError, ValueError):
        return {"found": False, "bbox": None, "confidence": 0.0, "reason": "invalid numeric grounding fields"}
    if not np.isfinite([x, y, w, h, confidence]).all() or w <= 0 or h <= 0:
        return {"found": False, "bbox": None, "confidence": 0.0, "reason": "invalid bbox values"}
    x = min(1.0, max(0.0, x))
    y = min(1.0, max(0.0, y))
    w = min(1.0 - x, max(0.0, w))
    h = min(1.0 - y, max(0.0, h))
    if w <= 0 or h <= 0:
        return {"found": False, "bbox": None, "confidence": 0.0, "reason": "bbox outside image"}
    return {"found": True, "bbox": [x, y, w, h], "confidence": min(1.0, max(0.0, confidence)), "reason": str(parsed.get("reason", ""))}


def _model_text(payload: dict[str, Any], api_format: str) -> str:
    if api_format == "gemini":
        parts = payload.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        return "\n".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
    choices = payload.get("choices", [])
    if not choices:
        return ""
    content = choices[0].get("message", {}).get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return ""


class _AsyncGrounder:
    def __init__(self, max_frame_side: int = 768):
        self.max_frame_side = max_frame_side
        self._requests: queue.Queue[tuple[np.ndarray, str, int] | None] = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._latest: dict[str, Any] | None = None
        self._request_id = 0
        self.dropped_requests = 0
        self._closed = False
        self._worker = threading.Thread(target=self._run, name="vision-grounder", daemon=True)
        self._worker.start()

    def submit(self, frame: np.ndarray, description: str) -> None:
        if self._closed or frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return
        self._request_id += 1
        item = (frame.copy(), str(description), self._request_id)
        try:
            self._requests.put_nowait(item)
        except queue.Full:
            try:
                self._requests.get_nowait()
                self.dropped_requests += 1
            except queue.Empty:
                pass
            try:
                self._requests.put_nowait(item)
            except queue.Full:
                self.dropped_requests += 1

    def poll(self) -> dict[str, Any] | None:
        with self._lock:
            result = None if self._latest is None else dict(self._latest)
        if result is not None:
            result["age_ms"] = max(0.0, (time.monotonic() - result["completed_monotonic"]) * 1000.0)
        return result

    def _run(self) -> None:
        while True:
            item = self._requests.get()
            if item is None:
                return
            frame, description, request_id = item
            try:
                result = self._infer(frame, description)
                result = parse_grounding_json(result)
            except Exception as exc:  # API/malformed input must not kill the frame loop.
                result = {"found": False, "bbox": None, "confidence": 0.0, "reason": f"grounder error: {type(exc).__name__}"}
            result.update({"request_id": request_id, "completed_monotonic": time.monotonic()})
            with self._lock:
                self._latest = result

    def _infer(self, frame: np.ndarray, description: str) -> dict[str, Any]:
        raise NotImplementedError

    def close(self, timeout: float = 1.0) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._requests.put_nowait(None)
        except queue.Full:
            try:
                self._requests.get_nowait()
                self._requests.put_nowait(None)
            except queue.Empty:
                pass
        self._worker.join(timeout=timeout)


class VisionGrounder(_AsyncGrounder):
    """Async VLM adapter; calls never run on the frame-processing thread."""
    def __init__(self, timeout_s: float = 8.0, max_frame_side: int = 768, max_retries: int = 2):
        _load_dotenv()
        super().__init__(max_frame_side=max_frame_side)
        self.api_url = os.getenv("VISION_API_URL", "").strip()
        self.api_key = os.getenv("VISION_API_KEY", "").strip()
        self.model = os.getenv("VISION_MODEL", "").strip()
        self.timeout_s = timeout_s
        self.max_retries = max(0, int(max_retries))
        configured = os.getenv("VISION_API_FORMAT", "").strip().lower()
        inferred = "gemini" if any(x in self.api_url.lower() for x in ("googleapis", "gemini")) else "openai"
        self.api_format = configured if configured in ("openai", "gemini") else inferred

    def _endpoint(self) -> str:
        if not self.api_url:
            raise RuntimeError("VISION_API_URL is not configured")
        if self.api_format == "gemini":
            url = self.api_url
            if ":generateContent" not in url:
                url = url.rstrip("/") + f"/models/{urllib.parse.quote(self.model)}:generateContent"
            parts = urllib.parse.urlsplit(url)
            query = dict(urllib.parse.parse_qsl(parts.query))
            if self.api_key:
                query["key"] = self.api_key
            return urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path, urllib.parse.urlencode(query), parts.fragment))
        if self.api_url.rstrip("/").endswith("/chat/completions"):
            return self.api_url
        return self.api_url.rstrip("/") + "/chat/completions"

    def _infer(self, frame: np.ndarray, description: str) -> dict[str, Any]:
        if not self.api_key:
            return {"found": False, "reason": "VISION_API_KEY is not configured"}
        if not self.model:
            return {"found": False, "reason": "VISION_MODEL is not configured"}
        height, width = frame.shape[:2]
        scale = min(1.0, self.max_frame_side / max(width, height))
        if scale < 1.0:
            frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if not ok:
            return {"found": False, "reason": "JPEG encoding failed"}
        image_b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
        prompt = (
            "Find the object described below in this image. Return ONLY one JSON object, no markdown: "
            '{"found": bool, "bbox": [x, y, w, h], "confidence": number, "reason": string}. '
            "bbox values are normalized to 0..1 relative to the full image. If absent, return found=false, bbox=null.\n"
            f"Description: {description}"
        )
        endpoint = self._endpoint()
        if self.api_format == "gemini":
            body = {"contents": [{"parts": [{"text": prompt}, {"inline_data": {"mime_type": "image/jpeg", "data": image_b64}}]}], "generationConfig": {"temperature": 0}}
            headers = {"Content-Type": "application/json"}
        else:
            body = {"model": self.model, "temperature": 0, "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}}]}]}
            headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}
        req = urllib.request.Request(endpoint, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                return parse_grounding_json(_model_text(payload, self.api_format))
            except urllib.error.HTTPError as exc:
                if exc.code == 429 and attempt < self.max_retries:
                    retry_after = exc.headers.get("Retry-After", "")
                    try:
                        delay = min(1.0, max(0.05, float(retry_after)))
                    except ValueError:
                        delay = 0.15 * (2 ** attempt)
                    time.sleep(delay)
                    continue
                return {"found": False, "reason": f"HTTP {exc.code}"}
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
                return {"found": False, "reason": f"API request failed: {type(exc).__name__}"}
        return {"found": False, "reason": "API retry limit reached"}


class MockGrounder(_AsyncGrounder):
    """Offline adapter: pasted JSON/file response or simple color-word detector."""
    COLOR_RANGES = {
        "green": [(np.array([35, 65, 45]), np.array([90, 255, 255]))],
        "yellow": [(np.array([18, 75, 60]), np.array([38, 255, 255]))],
        "blue": [(np.array([90, 70, 35]), np.array([135, 255, 255]))],
        "red": [(np.array([0, 80, 40]), np.array([12, 255, 255])), (np.array([168, 80, 40]), np.array([180, 255, 255]))],
        "orange": [(np.array([8, 90, 50]), np.array([24, 255, 255]))],
    }

    def __init__(self, response: str | None = None, response_path: str | None = None, max_frame_side: int = 768):
        super().__init__(max_frame_side=max_frame_side)
        self.response = response
        if response_path:
            try:
                self.response = Path(response_path).read_text(encoding="utf-8")
            except OSError:
                self.response = ""

    def _infer(self, frame: np.ndarray, description: str) -> dict[str, Any]:
        if self.response:
            return parse_grounding_json(self.response)
        lowered = description.lower()
        color = next((name for name in self.COLOR_RANGES if name in lowered), None)
        if color is None:
            return {"found": False, "reason": "offline rule supports color keywords: red, orange, yellow, green, blue"}
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lower, upper in self.COLOR_RANGES[color]:
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lower, upper))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        if count <= 1:
            return {"found": False, "reason": f"no {color} component"}
        idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        x, y, w, h, area = (int(v) for v in stats[idx])
        if area < 350:
            return {"found": False, "reason": f"{color} components too small"}
        fh, fw = mask.shape
        return {"found": True, "bbox": [x / fw, y / fh, w / fw, h / fh], "confidence": min(0.99, 0.55 + area / (fw * fh)), "reason": f"offline {color} color rule"}
