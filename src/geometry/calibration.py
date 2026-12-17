import cv2
import numpy as np


def matrix(points: list, width: float, length: float) -> np.ndarray:
    """Map clockwise image corners of a measured planar rectangle to metres."""
    p = np.float32(points)
    if (
        p.shape != (4, 2)
        or not np.isfinite(p).all()
        or not cv2.isContourConvex(p)
        or cv2.contourArea(p, oriented=True) < 100
        or min(width, length) <= 0
    ):
        raise ValueError("Choose a clockwise convex rectangle starting at top left")
    return cv2.getPerspectiveTransform(
        p, np.float32([[0, 0], [width, 0], [width, length], [0, length]])
    )
