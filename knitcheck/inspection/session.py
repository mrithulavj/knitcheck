"""One roll inspection, run on a worker thread and polled by the dashboard (or run headless)."""
from __future__ import annotations

import threading
import time
from collections import deque
from datetime import datetime

import numpy as np

from knitcheck.inference.detectors import AnomalyDetector, Detector, draw, heat_overlay
from knitcheck.inspection.grading import summarise
from knitcheck.inspection.motion import FixedSpeed, MeasuredMotion, orient
from knitcheck.inspection.store import Store, new_roll_id
from knitcheck.inspection.tracker import RollTracker


class InspectionSession:
    def __init__(self, source, detector: Detector, cfg: dict, store: Store | None = None, *, direction="down",
                 speed_m_min: float | None = None, field_of_view_mm: float | None = None, reference="", fabric="",
                 source_name="", calibration_frames: int = 0, show_heatmap=False):
        self.source, self.detector, self.cfg, self.store = source, detector, cfg["inspection"], store
        self.direction, self.speed = direction, speed_m_min
        self.fov = field_of_view_mm or self.cfg["field_of_view_mm"]
        self.reference, self.fabric, self.source_name = reference, fabric, source_name
        self.calibration_frames = calibration_frames if isinstance(detector, AnomalyDetector) else 0
        self.show_heatmap = show_heatmap
        self.roll_id, self.started = new_roll_id(), datetime.now()
        self.tracker, self.motion = RollTracker(self.cfg["min_hits"]), None
        self.frames, self.latency, self.done_at = 0, deque(maxlen=60), deque(maxlen=30)
        self.view, self.shape = None, None
        self.status, self.error, self.result = "ready", None, None
        self.lock, self._stop, self.thread = threading.Lock(), threading.Event(), None

    # --- control ---
    def start(self) -> "InspectionSession":
        self.status = "running"
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    @property
    def active(self) -> bool:
        return self.status in ("running", "calibrating")

    # --- work ---
    def run(self) -> dict | None:
        try:
            if self.calibration_frames:
                self._calibrate()
            self.status = "running"
            last_t = None
            while not self._stop.is_set():
                item = self.source.read()
                if item is None:
                    break
                self._process(orient(item[0], self.direction), item[1], 0.0 if last_t is None else item[1] - last_t)
                last_t = item[1]
        except Exception as e:  # shown to the operator; what was inspected so far is still saved
            self.error = str(e) or type(e).__name__
        finally:
            self.source.close()
        self._finish()
        return self.result

    def _calibrate(self) -> None:
        """Learns this fabric from its first frames, which the operator declares defect-free."""
        self.status, clean = "calibrating", []
        while len(clean) < self.calibration_frames and not self._stop.is_set():
            item = self.source.read()
            if item is None:
                break
            clean.append(orient(item[0], self.direction))
            with self.lock:
                self.view = clean[-1]
        if len(clean) < 4:
            raise RuntimeError("Too few frames to calibrate on.")
        self.detector = self.detector.calibrated(clean)

    def _process(self, frame: np.ndarray, t: float, dt: float) -> None:
        if self.motion is None:
            self.shape = frame.shape[:2]
            self.motion = FixedSpeed(self.speed, self.fov / self.shape[0]) if self.speed else MeasuredMotion()
        begin = time.perf_counter()
        found = self.detector.detect(frame)
        self.latency.append(time.perf_counter() - begin)
        moved = self.motion.step(frame, dt)
        base = frame
        if self.show_heatmap and isinstance(self.detector, AnomalyDetector):
            base = heat_overlay(frame, self.detector.last_map, self.detector.model.threshold)
        view = draw(base, found)
        with self.lock:
            self.tracker.update(found, moved, frame, t)
            self.view = view
            self.frames += 1
            self.done_at.append(time.perf_counter())

    # --- results ---
    @property
    def mm_per_px(self) -> float:
        return self.fov / self.shape[0] if self.shape else 0.0

    def length_m(self) -> float:
        return (self.tracker.travelled * self.mm_per_px + self.fov) / 1000 if self.frames else 0.0

    def defects(self) -> list[dict]:
        k, out = self.mm_per_px, []
        for i, t in enumerate(self.tracker.confirmed(), 1):
            a1, l1, a2, l2 = t.box
            out.append({"number": i, "category": t.category, "position_m": round((l1 + l2) / 2 * k / 1000, 3),
                        "across_mm": round((a1 + a2) / 2 * k, 1), "length_mm": round((l2 - l1) * k, 1),
                        "width_mm": round((a2 - a1) * k, 1), "confidence": round(t.confidence, 3),
                        "frames_seen": t.hits, "crop": t.crop})
        return out

    def summary(self, defects) -> dict:
        width = self.shape[1] * self.mm_per_px if self.shape else 0
        s = summarise(defects, self.length_m(), width, self.cfg["grade_min_length_m"], self.cfg["accept_points"])
        if not self.detector.trained:
            s["grade"] = "Demo only"
        return s

    def snapshot(self) -> dict:
        """Consistent copy of the live state for the dashboard."""
        with self.lock:
            defects = self.defects()
            fps = (len(self.done_at) - 1) / (self.done_at[-1] - self.done_at[0]) if len(self.done_at) > 1 else 0.0
            return {"status": self.status, "error": self.error, "view": self.view, "defects": defects,
                    "frames": self.frames, "length_m": self.length_m(), "fps": fps,
                    "latency_ms": 1000 * float(np.median(self.latency)) if self.latency else None,
                    "progress": self.source.progress, "summary": self.summary(defects) if self.frames else None}

    def _finish(self) -> None:
        with self.lock:
            defects = self.defects()
            if self.frames:
                how = f"fixed speed {self.speed:g} m/min" if self.speed else "measured from the video"
                if isinstance(self.motion, MeasuredMotion) and self.motion.steps:
                    how += f" ({100 * self.motion.uncertain / self.motion.steps:.0f}% of steps estimated)"
                roll = {"roll_id": self.roll_id, "reference": self.reference, "fabric": self.fabric,
                        "started": self.started.isoformat(timespec="seconds"),
                        "finished": datetime.now().isoformat(timespec="seconds"), "source": self.source_name,
                        "detector": self.detector.title, "detector_kind": self.detector.kind,
                        "trained": int(self.detector.trained), "provenance": self.detector.note,
                        "threshold": self.detector.threshold, "length_m": round(self.length_m(), 3),
                        "width_mm": round(self.shape[1] * self.mm_per_px, 1), "position_method": how,
                        "frames": self.frames, "summary": self.summary(defects),
                        "status": "incomplete" if self.error else "complete"}
                if self.store:
                    self.store.save_roll(roll, defects)
                self.result = {"roll": roll, "defects": defects}
            self.status = "failed" if self.error else "finished"
