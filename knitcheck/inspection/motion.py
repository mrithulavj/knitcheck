"""How far has the fabric moved? Needed to place defects along the roll and to count each one once."""
from __future__ import annotations

import cv2
import numpy as np

# rotation that makes the fabric travel down the image
_ROTATE = {"down": None, "up": cv2.ROTATE_180, "left": cv2.ROTATE_90_COUNTERCLOCKWISE, "right": cv2.ROTATE_90_CLOCKWISE}
DIRECTIONS = list(_ROTATE)


def orient(frame: np.ndarray, direction: str) -> np.ndarray:
    code = _ROTATE[direction]
    return frame if code is None else cv2.rotate(frame, code)


class FixedSpeed:
    """Known machine speed."""

    def __init__(self, metres_per_minute: float, mm_per_px: float):
        self.px_per_s = metres_per_minute * 1000 / 60 / mm_per_px

    def step(self, frame, dt: float) -> float:
        return self.px_per_s * dt


class MeasuredMotion:
    """Image-based displacement for fabric pulled by hand at a varying speed.

    Phase correlation on a band-passed image: the stitch grid repeats every few pixels and would
    give many equally good matches, so it is blurred away and only larger irregularities are used.
    Displacements above ~40% of the frame height per processed frame cannot be measured.
    """
    SIZE = 256
    MIN_RESPONSE = 0.04

    def __init__(self):
        self.prev, self.last_speed, self.uncertain, self.steps = None, 0.0, 0, 0

    def _prepare(self, frame):
        g = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (self.SIZE, self.SIZE), interpolation=cv2.INTER_AREA)
        g = g.astype(np.float32)
        g = cv2.GaussianBlur(g, (0, 0), 2.0) - cv2.GaussianBlur(g, (0, 0), 24)
        return g / (g.std() + 1e-3)

    def step(self, frame, dt: float) -> float:
        cur = self._prepare(frame)
        if self.prev is None:
            self.prev, self.window = cur, cv2.createHanningWindow((self.SIZE, self.SIZE), cv2.CV_32F)
            return 0.0
        (_, dy), response = cv2.phaseCorrelate(self.prev, cur, self.window)
        self.prev = cur
        self.steps += 1
        moved = dy * frame.shape[0] / self.SIZE
        if response < self.MIN_RESPONSE:  # keep the last speed rather than trust a weak match
            self.uncertain += 1
            return self.last_speed * dt
        moved = max(0.0, moved)  # the roll position never runs backwards
        self.last_speed = moved / dt if dt > 0 else self.last_speed
        return moved
