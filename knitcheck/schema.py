"""Shared vocabulary: defect classes, colours, detection record."""
from __future__ import annotations

from dataclasses import dataclass, field

CLASSES = ["needle_mark", "hole", "stain", "missing_yarn"]
ANOMALY = "anomaly"  # the anomaly model cannot name a defect
LABELS = {
    "needle_mark": "Needle mark",
    "hole": "Hole",
    "stain": "Stain",
    "missing_yarn": "Missing yarn",
    ANOMALY: "Unclassified anomaly",
}
# Fixed colour per category, everywhere (video overlay, charts, PDF).
COLOURS = {
    "needle_mark": "#257de0",
    "hole": "#f47230",
    "stain": "#00b894",
    "missing_yarn": "#f2a600",
    ANOMALY: "#6a4ce2",
}
MODEL_COLOURS = {"yolo": "#008a17", "anomaly": "#6a4ce2"}
MODEL_LABELS = {"yolo": "YOLO", "anomaly": "Anomaly (PatchCore)"}


@dataclass
class Detection:
    category: str
    confidence: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    extra: dict = field(default_factory=dict)


def bgr(hex_colour: str) -> tuple[int, int, int]:
    h = hex_colour.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)
