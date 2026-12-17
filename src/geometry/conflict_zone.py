import cv2
import numpy as np


def inside(poly: list, p) -> bool:
    return (
        len(poly) >= 3
        and cv2.pointPolygonTest(np.float32(poly), tuple(map(float, p)), False) >= 0
    )


def entry(poly: list, path: np.ndarray, dt: float) -> float | None:
    """First sampled occupancy, including current time."""
    return next((i * dt for i, p in enumerate(path) if inside(poly, p)), None)
