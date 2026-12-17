import cv2
import numpy as np


def project(points: list, H=None) -> np.ndarray:
    """Transform a sequence or preserve image coordinates."""
    p = np.float64(points).reshape(-1, 2)
    return cv2.perspectiveTransform(p[None], H)[0] if H is not None and len(p) else p


def bird(frame: np.ndarray, H: np.ndarray, w: float, h: float) -> np.ndarray:
    scale = 720 / max(w, h)
    return cv2.warpPerspective(
        frame,
        np.diag([scale, scale, 1]) @ H,
        (max(1, int(w * scale)), max(1, int(h * scale))),
    )
