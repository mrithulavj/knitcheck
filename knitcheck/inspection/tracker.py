"""Turns per-frame detections into one record per physical defect, in roll coordinates."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from knitcheck.schema import Detection


@dataclass
class Track:
    box: tuple[float, float, float, float]  # across1, along1, across2, along2 in roll pixels
    votes: dict = field(default_factory=lambda: defaultdict(float))
    best: dict = field(default_factory=dict)  # category -> highest confidence
    hits: int = 0
    crop: np.ndarray | None = None
    crop_confidence: float = -1.0
    seen_at: float = 0.0

    @property
    def category(self) -> str:
        return max(self.votes, key=self.votes.get)

    @property
    def confidence(self) -> float:
        return self.best[self.category]


def _overlap(a, b, slack) -> float:
    """Intersection over the smaller box, with some slack for position drift."""
    ax1, ay1, ax2, ay2 = a[0] - slack, a[1] - slack, a[2] + slack, a[3] + slack
    bx1, by1, bx2, by2 = b[0] - slack, b[1] - slack, b[2] + slack, b[3] + slack
    w, h = min(ax2, bx2) - max(ax1, bx1), min(ay2, by2) - max(ay1, by1)
    return 0.0 if w <= 0 or h <= 0 else w * h / min((ax2 - ax1) * (ay2 - ay1), (bx2 - bx1) * (by2 - by1))


class RollTracker:
    def __init__(self, min_hits: int = 2):
        self.min_hits, self.tracks, self.travelled = min_hits, [], 0.0
        self.active: list[Track] = []

    def update(self, detections: list[Detection], moved: float, frame: np.ndarray, time_s: float = 0.0) -> None:
        """`moved`: pixels the fabric advanced (down the image) since the previous frame."""
        self.travelled += moved
        h, w = frame.shape[:2]
        slack = 0.012 * max(h, w)
        self.active = [t for t in self.active if t.box[3] > self.travelled - 0.15 * h]
        pairs, rolled = [], []
        for i, d in enumerate(detections):
            x1, y1, x2, y2 = d.box
            r = (x1, self.travelled + h - y2, x2, self.travelled + h - y1)
            rolled.append(r)
            for j, t in enumerate(self.active):
                o = _overlap(r, t.box, slack)
                if o > 0.3:
                    pairs.append((o + 0.5 * (d.category in t.votes), i, j))
        used_d, used_t = {}, set()
        for _, i, j in sorted(pairs, reverse=True):
            if i not in used_d and j not in used_t:
                used_d[i] = self.active[j]
                used_t.add(j)
        for i, d in enumerate(detections):
            t = used_d.get(i)
            if t is None:
                t = Track(rolled[i], seen_at=time_s)
                self.active.append(t)
                self.tracks.append(t)
            r = rolled[i]
            if (r[2] - r[0]) * (r[3] - r[1]) > (t.box[2] - t.box[0]) * (t.box[3] - t.box[1]):
                t.box = r  # keep the most complete view
            t.hits += 1
            t.votes[d.category] += d.confidence
            t.best[d.category] = max(t.best.get(d.category, 0.0), d.confidence)
            touches_edge = d.box[1] < 3 or d.box[3] > h - 3
            if d.confidence - 0.3 * touches_edge > t.crop_confidence:
                t.crop_confidence = d.confidence - 0.3 * touches_edge
                m = int(0.08 * max(h, w))
                x1, y1, x2, y2 = (int(v) for v in d.box)
                t.crop = frame[max(0, y1 - m): y2 + m, max(0, x1 - m): x2 + m].copy()

    def confirmed(self) -> list[Track]:
        return sorted((t for t in self.tracks if t.hits >= self.min_hits), key=lambda t: t.box[1])
