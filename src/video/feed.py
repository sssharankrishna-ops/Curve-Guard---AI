import time

import cv2

from src.detection.vehicle import Detector

from .demo import demo


class Feed:
    """Decode constant-rate files on their media clock, devices on monotonic time."""

    def __init__(self, source, c: dict, detector=None):
        self.cap = None
        self.source = source
        self.i = 0
        if source != "Demo":
            self.detector = detector or Detector(c)
            if detector is not None:
                for tracker in getattr(detector.model.predictor, "trackers", []):
                    tracker.reset()
            self.cap = cv2.VideoCapture(source)
            if not self.cap.isOpened():
                self.close()
                raise OSError("Cannot open input")
            self.fps = self.cap.get(cv2.CAP_PROP_FPS)
            if isinstance(source, str) and not (0 < self.fps < 10000):
                self.close()
                raise ValueError("A recorded frame rate is required")

    def read(self) -> tuple:
        i = self.i
        self.i += 1
        if self.source == "Demo":
            if i > 100:
                raise EOFError
            return (*demo(i / 10), i / 10)
        ok, frame = self.cap.read()
        if not ok:
            if (
                isinstance(self.source, str)
                and i
                and i >= self.cap.get(cv2.CAP_PROP_FRAME_COUNT) - 1
            ):
                raise EOFError
            raise OSError("No frame received")
        now = time.monotonic() if isinstance(self.source, int) else i / self.fps
        return frame, self.detector(frame), now

    def close(self):
        if self.cap is not None:
            self.cap.release()
