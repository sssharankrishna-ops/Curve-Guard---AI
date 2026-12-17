import cv2
import numpy as np


def quality(frame: np.ndarray | None, c: dict) -> str:
    if frame is None or not frame.size:
        return "CAMERA_FAILURE"
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return (
        "LOW_VISIBILITY"
        if gray.mean() < c["light"] or cv2.Laplacian(gray, cv2.CV_64F).var() < c["blur"]
        else "CLEAR"
    )


class MotionGuard:
    """Flag unexplained change without inferring the object's class."""

    def __init__(self):
        self.previous = None
        self.until = float("-inf")

    def check(self, frame: np.ndarray, rows: list, now: float, c: dict) -> bool:
        gray = cv2.resize(
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
            (320, 180),
            interpolation=cv2.INTER_AREA,
        )
        prev, self.previous = self.previous, gray
        if rows:
            self.until = float("-inf")
            return False
        if (
            prev is None
            or (cv2.absdiff(prev, gray) > c["motion_delta"]).mean()
            >= c["motion_fraction"]
        ):
            self.until = now + c["motion_hold"]
        return now <= self.until
