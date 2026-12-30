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

    Phase correlation against a key frame. Two details matter on knit:
    - The stitch grid repeats every few pixels and matches itself at every repeat. Phase correlation
      gives all frequencies equal weight, so the low-pass has to be applied to the correlation itself;
      blurring the images beforehand has no effect.
    - Comparing consecutive frames adds a small error each time. The key frame is kept until the
      fabric has moved a quarter of the picture, so far fewer errors add up.
    Displacements above ~40% of the frame height per processed frame cannot be measured, and a pattern
    that repeats along the fabric (stripes) can still be confused with itself.
    """
    SIZE = 256
    CUTOFF = 1 / 14        # cycles per pixel: shorter repeats than ~14 px carry little weight
    MIN_RESPONSE = 0.08    # 1 = identical images

    def __init__(self):
        n = self.SIZE
        self.window = cv2.createHanningWindow((n, n), cv2.CV_32F)
        fy, fx = np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None]
        r = np.hypot(fy, fx)
        self.weight = np.exp(-(r / self.CUTOFF) ** 2) * (r > 1.5 / n)
        self.peak = np.fft.irfft2(self.weight, (n, n))[0, 0]
        self.key, self.last, self.offset, self.speed = None, None, 0.0, None
        self.uncertain, self.steps = 0, 0

    def _spectrum(self, frame):
        g = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (self.SIZE, self.SIZE), interpolation=cv2.INTER_AREA)
        g = g.astype(np.float32)
        return np.fft.rfft2((g - cv2.GaussianBlur(g, (0, 0), 30)) * self.window)

    def _displacement(self, cur, expected: float | None) -> tuple[float, float]:
        """Vertical shift from the key frame (small-image pixels) and match quality."""
        n = self.SIZE
        cross = cur * np.conj(self.key)
        surface = np.fft.irfft2(cross / (np.abs(cross) + 1e-6) * self.weight, (n, n)) / self.peak
        side = n // 12  # fabric may wander sideways a little
        column = np.maximum(surface[:, :side].max(1), surface[:, -side:].max(1))
        dy = np.fft.fftfreq(n, 1 / n)
        best = int(column.argmax())
        if expected is not None:  # prefer the repeat that agrees with the current speed
            near = int((column * np.exp(-((dy - expected) / 14) ** 2 / 2)).argmax())
            if column[near] > 0.4 * column[best]:
                best = near
        a, b, c = column[best - 1], column[best], column[(best + 1) % n]
        sub = 0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c < 0 else 0.0
        return float(dy[best] + np.clip(sub, -0.5, 0.5)), float(b)

    def step(self, frame, dt: float) -> float:
        cur, scale = self._spectrum(frame), frame.shape[0] / self.SIZE
        if self.key is None:
            self.key = self.last = cur
            return 0.0
        self.steps += 1
        advance = (self.speed or 0.0) * dt
        if self.offset + advance > 0.25 * self.SIZE:  # too little overlap left with the key frame
            self.key, self.offset = self.last, 0.0
        offset, response = self._displacement(cur, None if self.speed is None else self.offset + advance)
        if response < self.MIN_RESPONSE and self.offset:
            self.key, self.offset = self.last, 0.0
            offset, response = self._displacement(cur, advance)
        lost = response < self.MIN_RESPONSE or offset - self.offset < -3  # the fabric does not run backwards
        if lost:  # keep the last speed rather than trust a bad match
            self.uncertain += 1
            offset = self.offset + advance
        moved = offset - self.offset
        if dt > 0:
            now = max(0.0, moved / dt)
            self.speed = now if self.speed is None else 0.5 * self.speed + 0.5 * now
        self.offset, self.last = offset, cur
        if lost:
            self.key, self.offset = cur, 0.0
        return moved * scale
