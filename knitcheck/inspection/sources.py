"""Video files and live cameras behind one interface: read() -> (frame, seconds) or None."""
from __future__ import annotations

import threading
import time

import cv2


class FileSource:
    """Every `stride`-th frame, with time taken from the file's frame rate, not from processing speed."""
    live = False

    def __init__(self, path: str, stride: int = 1):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise RuntimeError("This video could not be opened. Try an MP4 (H.264) file.")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if 1 <= fps <= 240 else 25.0
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.stride, self.index = max(1, stride), 0

    def read(self):
        for _ in range(self.stride - 1 if self.index else 0):
            if not self.cap.grab():
                return None
            self.index += 1
        ok, frame = self.cap.read()
        if not ok:
            return None
        t = self.index / self.fps
        self.index += 1
        return frame, t

    @property
    def progress(self) -> float | None:
        return min(1.0, self.index / self.total) if self.total > 0 else None

    def close(self):
        self.cap.release()


class LiveSource:
    """Webcam index or phone-camera URL. A reader thread keeps only the newest frame, so a slow
    detector skips frames instead of falling behind the fabric."""
    live, progress = True, None

    def __init__(self, address: int | str, timeout: float = 8.0):
        self.cap = cv2.VideoCapture(address)
        if not self.cap.isOpened():
            raise RuntimeError(f"No camera at {address!r}. Check that it is connected and not used by another program.")
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.timeout, self.lock = timeout, threading.Condition()
        self.latest, self.running, self.start = None, True, time.monotonic()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.02)
                continue
            with self.lock:
                self.latest = (frame, time.monotonic() - self.start)
                self.lock.notify()

    def read(self):
        with self.lock:
            if not self.lock.wait_for(lambda: self.latest is not None, self.timeout):
                raise RuntimeError("The camera stopped sending frames.")
            item, self.latest = self.latest, None
            return item

    def close(self):
        self.running = False
        self.thread.join(timeout=2)
        self.cap.release()
