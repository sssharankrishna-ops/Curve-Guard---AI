import os
from pathlib import Path

os.environ["YOLO_OFFLINE"] = "true"


class Detector:
    """Own one model and persistent ByteTrack predictor per input."""

    def __init__(self, c: dict):
        from ultralytics import YOLO

        path = Path("models") / c["model"]
        if not path.exists():
            raise FileNotFoundError(f"Place official weights in {path}")
        self.model = YOLO(str(path))
        self.c = c

    def __call__(self, frame) -> list:
        c = self.c
        result = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            device=c["device"],
            imgsz=c["resolution"],
            classes=[2, 3, 5, 7],
            conf=c["confidence"],
            verbose=False,
        )[0]
        boxes = result.boxes.cpu()
        if boxes.id is None:
            return []
        return [
            (int(i), result.names[int(k)], float(s), b.tolist())
            for i, k, s, b in zip(boxes.id, boxes.cls, boxes.conf, boxes.xyxy)
        ]
