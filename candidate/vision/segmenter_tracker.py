"""Mask-based local segmentation, tracking, and per-frame spatial metrics."""
from __future__ import annotations

import math
import time
from typing import Any

import cv2
import numpy as np


def mask_geometry(mask: np.ndarray) -> dict[str, Any]:
    """Return geometry from a binary mask. Angle is clockwise from image +X, modulo 180."""
    binary = (mask > 0).astype(np.uint8) * 255
    area = int(cv2.countNonZero(binary))
    if area == 0:
        return {"centroid_px": None, "bbox": None, "orientation_deg": None, "area_px": 0}
    moments = cv2.moments(binary, binaryImage=True)
    cx = float(moments["m10"] / moments["m00"])
    cy = float(moments["m01"] / moments["m00"])
    ys, xs = np.nonzero(binary)
    x, y, w, h = cv2.boundingRect(np.column_stack((xs, ys)).astype(np.int32))
    coords = np.column_stack((xs.astype(np.float64) - cx, ys.astype(np.float64) - cy))
    cov = coords.T @ coords / max(1, area)
    values, vectors = np.linalg.eigh(cov)
    axis = vectors[:, int(np.argmax(values))]
    angle = math.degrees(math.atan2(float(axis[1]), float(axis[0])))
    angle = (angle + 90.0) % 180.0 - 90.0
    return {"centroid_px": [cx, cy], "bbox": [int(x), int(y), int(w), int(h)], "orientation_deg": float(angle), "area_px": area}


class SegmenterTracker:
    def __init__(self, grounder, keyframe_interval: int = 12, lost_request_interval: int = 4,
                 max_missed: int = 3, max_grounding_age_ms: float = 2500.0,
                 min_component_area: int = 20, max_speed_px_s: float = 1000.0):
        self.grounder = grounder
        self.keyframe_interval = max(1, int(keyframe_interval))
        self.lost_request_interval = max(1, int(lost_request_interval))
        self.max_missed = max(1, int(max_missed))
        self.max_grounding_age_ms = max_grounding_age_ms
        self.min_component_area = min_component_area
        self.max_speed_px_s = max_speed_px_s
        self.frame_idx = 0
        self.status = "LOST"
        self.last_box: tuple[int, int, int, int] | None = None
        self.last_mask: np.ndarray | None = None
        self.hist: np.ndarray | None = None
        self.missed = 0
        self.negative_groundings = 0
        self.last_ground_request = -10**9
        self.last_ground_id = -1
        self.last_ground_age_ms: float | None = None
        self.prev_raw_center: tuple[float, float] | None = None
        self.prev_timestamp: float | None = None
        self.smooth_center: tuple[float, float] | None = None
        self.last_description: str | None = None

    def process_frame(self, frame: np.ndarray, timestamp: float, description: str) -> dict[str, Any]:
        started = time.perf_counter()
        self.frame_idx += 1
        self.last_description = description
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0 or frame.ndim != 3:
            return self._empty_result(None, timestamp, time.perf_counter() - started)
        if frame.shape[2] != 3:
            return self._empty_result(frame, timestamp, time.perf_counter() - started)

        if self._should_request_grounding():
            try:
                self.grounder.submit(frame, description)
                self.last_ground_request = self.frame_idx
            except Exception:
                pass
        grounding = self.grounder.poll()
        self.last_ground_age_ms = grounding.get("age_ms") if grounding else None
        new_box = None
        newly_initialized = False
        if grounding and grounding.get("request_id", -1) > self.last_ground_id:
            self.last_ground_id = grounding["request_id"]
            age_ok = grounding.get("age_ms", 0.0) <= self.max_grounding_age_ms
            if age_ok and grounding.get("found"):
                box = self._normalized_box_to_pixels(grounding.get("bbox"), frame.shape[1], frame.shape[0])
                if box and self._grounding_is_consistent(box):
                    new_box = box
                    self.negative_groundings = 0
            elif age_ok:
                self.negative_groundings += 1

        if new_box is not None and self.status in ("LOST", "REACQUIRING"):
            self._initialize_from_box(frame, new_box)
            if self.last_mask is not None:
                self.status = "REACQUIRING"
                self.missed = 0
                newly_initialized = True

        if self.negative_groundings >= 2 and self.status != "LOST":
            self._lose_track()

        geometry = None
        if self.last_mask is not None and self.hist is not None:
            if newly_initialized:
                geometry = mask_geometry(self.last_mask)
            else:
                tracked = self._track(frame, timestamp)
                if tracked is None:
                    self.missed += 1
                    self.status = "LOST" if self.missed >= self.max_missed else "REACQUIRING"
                    self.last_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
                    geometry = None
                    if self.status == "LOST":
                        self._lose_track(keep_status=True)
                else:
                    self.last_mask, self.last_box, geometry = tracked
                    self.missed = 0
                    self.status = "TRACKING"

        if self.status == "LOST" or geometry is None:
            return self._empty_result(frame, timestamp, time.perf_counter() - started)

        area = int(cv2.countNonZero(self.last_mask))
        if area < self.min_component_area:
            self.missed += 1
            self.status = "LOST" if self.missed >= self.max_missed else "REACQUIRING"
            self.last_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
            if self.status == "LOST":
                self._lose_track(keep_status=True)
            return self._empty_result(frame, timestamp, time.perf_counter() - started)

        raw = tuple(geometry["centroid_px"])
        dt = None if self.prev_timestamp is None else max(1e-6, float(timestamp) - self.prev_timestamp)
        if self.prev_raw_center is None or self.smooth_center is None or self.status == "REACQUIRING":
            displacement = 0.0
            velocity = [0.0, 0.0]
            self.smooth_center = raw
        else:
            dx, dy = raw[0] - self.prev_raw_center[0], raw[1] - self.prev_raw_center[1]
            displacement = math.hypot(dx, dy)
            velocity = [dx / dt, dy / dt] if dt else [0.0, 0.0]
            alpha = 0.35
            self.smooth_center = (self.smooth_center[0] + alpha * (raw[0] - self.smooth_center[0]),
                                  self.smooth_center[1] + alpha * (raw[1] - self.smooth_center[1]))
        self.prev_raw_center, self.prev_timestamp = raw, float(timestamp)
        h, w = frame.shape[:2]
        x, y, bw, bh = geometry["bbox"]
        latency = max(1e-6, time.perf_counter() - started)
        return {
            "frame_idx": self.frame_idx,
            "timestamp_ms": float(timestamp) * 1000.0,
            "status": self.status,
            "centroid_px": [float(raw[0]), float(raw[1])],
            "centroid_norm": [float(raw[0] / w), float(raw[1] / h)],
            "centroid_smooth_px": [float(self.smooth_center[0]), float(self.smooth_center[1])],
            "bbox": [int(x), int(y), int(bw), int(bh)],
            "bbox_norm": [x / w, y / h, bw / w, bh / h],
            "orientation_deg": geometry["orientation_deg"],
            "area_px": area,
            "area_pct": 100.0 * area / (w * h),
            "displacement_px": displacement,
            "velocity_px_s": velocity,
            "fps_instant": 1.0 / latency,
            "vlm_sync_age_ms": self.last_ground_age_ms,
            "mask": self.last_mask.copy(),
        }

    def _should_request_grounding(self) -> bool:
        if self.frame_idx == 1:
            return True
        if self.status == "LOST":
            return self.frame_idx - self.last_ground_request >= self.lost_request_interval
        return self.frame_idx % self.keyframe_interval == 0

    def _normalized_box_to_pixels(self, bbox, width: int, height: int):
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            return None
        try:
            x, y, w, h = (float(v) for v in bbox)
        except (TypeError, ValueError):
            return None
        if w <= 0 or h <= 0:
            return None
        x0 = max(0, min(width - 1, int(round(x * width))))
        y0 = max(0, min(height - 1, int(round(y * height))))
        x1 = max(x0 + 1, min(width, int(round((x + w) * width))))
        y1 = max(y0 + 1, min(height, int(round((y + h) * height))))
        return x0, y0, x1 - x0, y1 - y0

    def _grounding_is_consistent(self, box: tuple[int, int, int, int]) -> bool:
        if self.status in ("LOST", "REACQUIRING") or self.last_box is None:
            return True
        x, y, w, h = box
        lx, ly, lw, lh = self.last_box
        c1, c2 = (x + w / 2, y + h / 2), (lx + lw / 2, ly + lh / 2)
        return math.hypot(c1[0] - c2[0], c1[1] - c2[1]) <= max(80.0, math.hypot(lw, lh) * 2.5)

    def _initialize_from_box(self, frame: np.ndarray, box: tuple[int, int, int, int]) -> None:
        h, w = frame.shape[:2]
        x, y, bw, bh = box
        pad_x, pad_y = max(5, int(bw * 0.18)), max(5, int(bh * 0.18))
        x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
        x1, y1 = min(w, x + bw + pad_x), min(h, y + bh + pad_y)
        roi = frame[y0:y1, x0:x1]
        rh, rw = roi.shape[:2]
        if rw < 3 or rh < 3:
            return
        local_x, local_y = x - x0, y - y0
        rect_x, rect_y = max(0, local_x), max(0, local_y)
        rect_w, rect_h = min(bw, rw - rect_x), min(bh, rh - rect_y)
        gc_mask = np.zeros((rh, rw), np.uint8)
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(roi, gc_mask, (rect_x, rect_y, max(1, rect_w), max(1, rect_h)), bgd, fgd, 2, cv2.GC_INIT_WITH_RECT)
            local = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        except cv2.error:
            local = np.zeros((rh, rw), np.uint8)
        full = np.zeros((h, w), np.uint8)
        full[y0:y1, x0:x1] = local
        full = self._clean_mask(full)
        if cv2.countNonZero(full) < self.min_component_area:
            # Pixel-color fallback for flat synthetic/object regions. The box
            # constrains search only; the mask is selected from measured colors.
            crop = frame[y:y + bh, x:x + bw]
            crop_hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            ch, cw = crop_hsv.shape[:2]
            sample = crop_hsv[max(0, ch // 5):max(1, ch * 4 // 5), max(0, cw // 5):max(1, cw * 4 // 5)]
            if sample.size:
                median = np.median(sample.reshape(-1, 3), axis=0)
                hue_delta = np.abs(crop_hsv[:, :, 0].astype(np.float32) - float(median[0]))
                hue_delta = np.minimum(hue_delta, 180.0 - hue_delta)
                sat_delta = np.abs(crop_hsv[:, :, 1].astype(np.float32) - float(median[1]))
                val_delta = np.abs(crop_hsv[:, :, 2].astype(np.float32) - float(median[2]))
                color_mask = ((hue_delta <= 12.0) & (sat_delta <= 70.0) & (val_delta <= 80.0)).astype(np.uint8) * 255
                full[y:y + bh, x:x + bw] = self._clean_mask(color_mask)
            full = self._clean_mask(full)
        full = self._largest_component(full)
        if cv2.countNonZero(full) < self.min_component_area:
            return
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], full, [32, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 255, cv2.NORM_MINMAX)
        self.hist = hist
        self.last_mask = full
        self.last_box = mask_geometry(full)["bbox"]
        self.prev_raw_center = None
        self.prev_timestamp = None
        self.smooth_center = None

    def _track(self, frame: np.ndarray, timestamp: float):
        if self.last_box is None or self.last_mask is None or self.hist is None:
            return None
        h, w = frame.shape[:2]
        x, y, bw, bh = self.last_box
        prev_geom = mask_geometry(self.last_mask)
        if prev_geom["centroid_px"] is None:
            return None
        cx, cy = prev_geom["centroid_px"]
        dt = 1.0 / 30.0 if self.prev_timestamp is None else max(1.0 / 120.0, min(0.5, float(timestamp) - self.prev_timestamp))
        vx, vy = (0.0, 0.0)
        if self.prev_raw_center is not None:
            # Velocity is bounded so one bad segmentation cannot launch the ROI.
            vx = max(-self.max_speed_px_s, min(self.max_speed_px_s, (cx - self.prev_raw_center[0]) / dt))
            vy = max(-self.max_speed_px_s, min(self.max_speed_px_s, (cy - self.prev_raw_center[1]) / dt))
        pred_x, pred_y = cx + vx * dt, cy + vy * dt
        rx, ry = max(40, int(bw * 1.8)), max(40, int(bh * 1.8))
        x0, y0 = max(0, int(pred_x - rx)), max(0, int(pred_y - ry))
        x1, y1 = min(w, int(pred_x + rx)), min(h, int(pred_y + ry))
        if x1 <= x0 or y1 <= y0:
            return None
        hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        prob = cv2.calcBackProject([hsv], [0, 1], self.hist, [0, 180, 0, 256], 1)
        sat = hsv[:, :, 1] >= 35
        val = hsv[:, :, 2] >= 30
        binary = np.where((prob >= 24) & sat & val, 255, 0).astype(np.uint8)
        binary = self._clean_mask(binary)
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, 8)
        if count <= 1:
            return None
        prev_area = max(1, cv2.countNonZero(self.last_mask))
        prev_roi = self.last_mask[y0:y1, x0:x1]
        kernel = np.ones((5, 5), np.uint8)
        prev_dilated = cv2.dilate(prev_roi, kernel)
        best = None
        best_score = -1e9
        predicted = (pred_x, pred_y)
        for label in range(1, count):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area < self.min_component_area or area / prev_area < 0.22 or area / prev_area > 4.0:
                continue
            lx, ly, lw, lh = (int(stats[label, i]) for i in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
            comp = (labels == label).astype(np.uint8) * 255
            overlap = cv2.countNonZero(cv2.bitwise_and(comp, prev_dilated)) / max(1, area)
            ccx, ccy = float(centroids[label, 0] + x0), float(centroids[label, 1] + y0)
            dist = math.hypot(ccx - predicted[0], ccy - predicted[1])
            if dist > max(45.0, self.max_speed_px_s * dt * 1.35):
                continue
            area_score = min(area / prev_area, prev_area / area)
            score = 1.8 * overlap + 0.45 * area_score - 0.006 * dist
            if score > best_score:
                best_score, best = score, (label, comp, area, ccx, ccy)
        if best is None:
            return None
        label, comp, area, _, _ = best
        full = np.zeros((h, w), np.uint8)
        full[y0:y1, x0:x1] = comp
        full = self._largest_component(self._clean_mask(full))
        geometry = mask_geometry(full)
        if geometry["area_px"] < self.min_component_area:
            return None
        new_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hist_new = cv2.calcHist([new_hsv], [0, 1], full, [32, 32], [0, 180, 0, 256])
        cv2.normalize(hist_new, hist_new, 0, 255, cv2.NORM_MINMAX)
        self.hist = cv2.addWeighted(self.hist, 0.94, hist_new, 0.06, 0)
        return full, geometry["bbox"], geometry

    @staticmethod
    def _clean_mask(mask: np.ndarray) -> np.ndarray:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        clean = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
        return cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel)

    @staticmethod
    def _largest_component(mask: np.ndarray) -> np.ndarray:
        count, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
        if count <= 1:
            return np.zeros(mask.shape[:2], dtype=np.uint8)
        idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        return (labels == idx).astype(np.uint8) * 255

    def _lose_track(self, keep_status: bool = False) -> None:
        self.last_mask = None
        self.last_box = None
        self.hist = None
        self.missed = 0
        self.prev_raw_center = None
        self.prev_timestamp = None
        self.smooth_center = None
        if not keep_status:
            self.status = "LOST"

    def _empty_result(self, frame: np.ndarray | None, timestamp: float, elapsed: float) -> dict[str, Any]:
        h, w = (frame.shape[:2] if frame is not None and frame.ndim >= 2 else (0, 0))
        mask = np.zeros((h, w), dtype=np.uint8)
        return {
            "frame_idx": self.frame_idx,
            "timestamp_ms": float(timestamp) * 1000.0,
            "status": "LOST" if self.status != "REACQUIRING" else "REACQUIRING",
            "centroid_px": None,
            "centroid_norm": None,
            "centroid_smooth_px": None,
            "bbox": None,
            "bbox_norm": None,
            "orientation_deg": None,
            "area_px": 0,
            "area_pct": 0.0,
            "displacement_px": 0.0,
            "velocity_px_s": [0.0, 0.0],
            "fps_instant": 1.0 / max(1e-6, elapsed),
            "vlm_sync_age_ms": self.last_ground_age_ms,
            "mask": mask,
        }

    def close(self) -> None:
        if hasattr(self.grounder, "close"):
            self.grounder.close()
