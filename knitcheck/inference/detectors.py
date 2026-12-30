"""One interface over every detector, trained or demo."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from knitcheck.config import MODELS
from knitcheck.data.preprocess import correct_illumination
from knitcheck.models.card import read_card, update_card
from knitcheck.schema import ANOMALY, CLASSES, LABELS, MODEL_LABELS, Detection, bgr, COLOURS


class Detector:
    kind = "base"
    trained = True
    title = ""
    note = ""          # provenance, shown in the UI and printed in reports
    threshold = 0.25   # a detection is reported at or above this confidence
    card: dict = {}

    def detect(self, frame: np.ndarray) -> list[Detection]:
        raise NotImplementedError


class YoloDetector(Detector):
    kind = "yolo"

    def __init__(self, folder: Path):
        from ultralytics import YOLO, settings

        settings.update({"sync": False})
        self.folder, self.card = Path(folder), read_card(folder)
        self.model = YOLO(str(self.folder / "weights.pt"))
        self.imgsz, self.threshold = self.card["imgsz"], self.card["confidence_threshold"]
        self.note = self.card["note"]
        self.title = f"{MODEL_LABELS['yolo']}, trained on {self.card['trained_on']}"

    def detect(self, frame, threshold: float | None = None):
        img = correct_illumination(frame, self.card["illumination"])
        r = self.model.predict(img, imgsz=self.imgsz, conf=self.threshold if threshold is None else threshold,
                               iou=0.5, verbose=False)[0]
        b = r.boxes
        return [Detection(CLASSES[int(c)], float(p), tuple(map(float, xy)))
                for c, p, xy in zip(b.cls.tolist(), b.conf.tolist(), b.xyxy.tolist())]

    def set_threshold(self, value: float) -> None:
        """Stores the operating point chosen on the validation split."""
        self.threshold = value
        self.card = update_card(self.folder, confidence_threshold=value)


class AnomalyDetector(Detector):
    kind = "anomaly"

    def __init__(self, folder: Path | None = None, model=None, note: str = ""):
        from knitcheck.models.patchcore import PatchCore

        if folder is not None:
            self.card = read_card(folder)
            model, note = PatchCore.load(Path(folder) / "patchcore.pt"), self.card["note"]
        self.model, self.note = model, note
        self.title = f"{MODEL_LABELS['anomaly']}, " + (f"trained on {self.card['trained_on']}" if self.card
                                                       else "calibrated for this fabric")
        self.threshold = 0.5
        self.last_map: np.ndarray | None = None

    def confidence(self, score: float) -> float:
        """Maps distance to 0..1 with 0.5 exactly at the alarm threshold. A ranking aid, not a probability."""
        z = (score / self.model.threshold - 1) * 6
        return float(1 / (1 + np.exp(-np.clip(z, -30, 30))))

    def detect(self, frame):
        self.last_map = self.model.anomaly_map(frame)
        return [Detection(ANOMALY, self.confidence(s), box, {"distance": s})
                for s, box in self.model.boxes(self.last_map, *frame.shape[:2])]

    def calibrated(self, clean_frames) -> "AnomalyDetector":
        """New detector for one fabric, from defect-free frames of that fabric."""
        note = f"Memory bank rebuilt from {len(clean_frames)} frames of this fabric, assumed defect-free by the operator."
        return AnomalyDetector(model=self.model.refit_for_fabric(clean_frames), note=note)


class DemoDetector(Detector):
    """Hand-written image rules used when no trained model exists. Not machine learning."""
    kind, trained = "demo", False
    title = "Demo mode (image rules, no trained model)"
    note = "DEMO MODE: hand-written image rules, not a trained model. Results show the workflow, not detection quality."
    threshold = 0.5

    def detect(self, frame):
        s = 416 / max(frame.shape[:2])
        small = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
        fine = cv2.GaussianBlur(lab, (0, 0), 2.5)          # hides the stitches
        diff = np.abs(fine - cv2.GaussianBlur(lab, (0, 0), 30)).max(2)  # removes slow shading
        z = (diff - np.median(diff)) / (1.4826 * np.median(np.abs(diff - np.median(diff))) + 0.6)
        mask = cv2.morphologyEx((z > 6).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((13, 5), np.uint8))
        n, lab_id, stats, _ = cv2.connectedComponentsWithStats(mask)
        out = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < 20:
                continue
            peak = float(z[lab_id == i].max())
            kind = ("missing_yarn" if w > 3 * h else "needle_mark" if h > 2.5 * w
                    else "hole" if max(w, h) < 45 else "stain")
            out.append(Detection(kind, float(min(0.99, peak / (peak + 6))), (x / s, y / s, (x + w) / s, (y + h) / s)))
        return sorted(out, key=lambda d: -d.confidence)[:15]


def available_models() -> dict[str, tuple[str, Path]]:
    """Title -> (kind, folder) for every trained model on disk, newest dataset types first."""
    found = {}
    for card in sorted(MODELS.glob("*/*/card.json")):
        kind, folder = card.parent.name, card.parent
        weights = folder / ("weights.pt" if kind == "yolo" else "patchcore.pt")
        if weights.exists() and kind in ("yolo", "anomaly"):
            found[f"{'YOLO' if kind == 'yolo' else 'Anomaly'} ({folder.parent.name})"] = (kind, folder)
    order = {"fabrid": 0, "combined": 0, "local": 1, "synthetic": 2}
    return dict(sorted(found.items(), key=lambda kv: (order.get(kv[1][1].parent.name, 1), kv[1][0] != "yolo")))


def load_detector(kind: str, folder: Path | None = None) -> Detector:
    return {"yolo": YoloDetector, "anomaly": AnomalyDetector}[kind](folder) if kind != "demo" else DemoDetector()


def draw(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Boxes with category and confidence."""
    out = frame.copy()
    k = max(frame.shape[:2]) / 900
    t, fs = max(1, round(2 * k)), max(0.42, 0.6 * k)
    for d in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in d.box)
        c, text = bgr(COLOURS[d.category]), f"{LABELS[d.category]} {d.confidence:.2f}"
        cv2.rectangle(out, (x1, y1), (x2, y2), c, t)
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        x = min(max(0, x1), max(0, frame.shape[1] - w - 6))
        y = y1 - 4 if y1 - h - 8 >= 0 else min(frame.shape[0] - 4, y2 + h + 6)
        cv2.rectangle(out, (x, y - h - 4), (x + w + 6, y + 4), (28, 28, 28), -1)
        cv2.rectangle(out, (x, y - h - 4), (x + 2, y + 4), c, -1)
        cv2.putText(out, text, (x + 5, y), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def heat_overlay(frame: np.ndarray, amap: np.ndarray, threshold: float) -> np.ndarray:
    """Single-hue overlay of the anomaly distance; opacity reaches its maximum at 1.5x the threshold."""
    a = np.clip(cv2.resize(amap, frame.shape[1::-1], interpolation=cv2.INTER_CUBIC) / threshold - 0.6, 0, 0.9)[..., None]
    return (frame * (1 - a) + np.array(bgr(COLOURS[ANOMALY]), np.float32) * a).astype(np.uint8)
