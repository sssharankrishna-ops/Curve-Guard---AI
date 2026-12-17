import cv2
import numpy as np


def demo(t: float) -> tuple:
    """Synthetic crossing with exact image-space observations."""
    frame = np.full((480, 860, 3), (48, 51, 31), np.uint8)
    for i in range(0, 860, 28):
        for j in range(0, 480, 28):
            cv2.circle(frame, (i, j), 1, (70, 80, 48), 1)
    for start, end in [((0, 240), (860, 240)), ((430, 0), (430, 480))]:
        for w, color in [(154, (132, 145, 137)), (146, (51, 45, 40))]:
            cv2.line(frame, start, end, color, w)
    for i in range(0, 860, 36):
        if abs(i - 420) > 90:
            cv2.line(frame, (i, 240), (i + 17, 240), (150, 155, 160), 2)
        if abs(i - 230) > 90:
            cv2.line(frame, (430, i), (430, i + 17), (150, 155, 160), 2)
    rows = []
    for i, label, x, y, w, h, color in [
        (1, "car", int(120 + 60 * t), 213, 44, 22, (216, 155, 64)),
        (2, "truck", 465, int(429 - 40 * t), 26, 54, (54, 144, 234)),
    ]:
        b = [x - w // 2, y - h, x + w // 2, y]
        cv2.rectangle(frame, b[:2], b[2:], color, -1)
        cv2.rectangle(frame, (b[0] + 5, b[1] + 5), (x + 4, y - 6), (60, 54, 50), -1)
        rows.append((i, label, 1.0, b))
    return frame, rows


ROAD = dict(zone=[[444, 192], [486, 192], [486, 234], [444, 234]])
