import cv2
import numpy as np


def draw(frame: np.ndarray, road: dict) -> np.ndarray:
    """Render piecewise linear curves and shaded regions."""
    out = frame.copy()
    for key, color in dict(
        edge=(225, 220, 212),
        lane=(235, 200, 60),
        blind=(190, 86, 173),
        zone=(30, 150, 255),
        corners=(140, 240, 55),
    ).items():
        points = np.int32(road.get(key, []))
        if not len(points):
            continue
        if key in ("blind", "zone") and len(points) >= 3:
            out = cv2.addWeighted(
                out, 0.78, cv2.fillPoly(out.copy(), [points], color), 0.22, 0
            )
        cv2.polylines(out, [points], key not in ("lane", "edge"), color, 2, cv2.LINE_AA)
        for p in points:
            cv2.circle(out, p, 4, color, -1)
    return out
