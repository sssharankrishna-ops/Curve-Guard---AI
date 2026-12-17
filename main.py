"""Session-scoped processing independent of Streamlit."""

import hashlib
import json

import cv2
import numpy as np

from src.alerts.log import Logger
from src.geometry.calibration import matrix
from src.geometry.conflict_zone import inside
from src.geometry.perspective import project
from src.geometry.road_mapper import draw
from src.intelligence.occlusion_analyzer import visibility
from src.intelligence.risk_reasoner import assess
from src.intelligence.visibility_monitor import MotionGuard, quality
from src.tracking.history import History


class Pipeline:
    def __init__(self, c: dict, road: dict, source: str, camera: str):
        self.c, self.road = c.copy(), road.copy()
        self.H = (
            matrix(road["corners"], road["width"], road["length"])
            if road.get("metric")
            else None
        )
        self.zone = project(road.get("zone", []), self.H)
        self.unit = "m" if self.H is not None else "px"
        self.meta = dict(
            source=source,
            camera=camera,
            road=road.get("name", "Default")
            + "-"
            + hashlib.sha256(json.dumps(road, sort_keys=True).encode()).hexdigest()[
                :10
            ],
            unit=self.unit,
        )
        self.history = History()
        self.guard = MotionGuard()
        self.logger = Logger()
        self.tracks = []
        self.image = None

    def process(self, frame, rows: list, now: float) -> dict:
        c = self.c
        self.raw = frame
        self.meta["seconds"] = now
        state = quality(frame, c)
        if frame is not None:
            if list(frame.shape[:2]) != self.road.get("shape", list(frame.shape[:2])):
                raise ValueError("Road and video dimensions differ")
            if self.H is not None:
                valid = [
                    row
                    for row in rows
                    if inside(
                        self.road["corners"], ((row[3][0] + row[3][2]) / 2, row[3][3])
                    )
                ]
                if len(valid) != len(rows) and state == "CLEAR":
                    state = "TRACKING_UNCERTAIN"
                rows = valid
            unexplained = self.guard.check(frame, rows, now, c)
            if unexplained and state == "CLEAR":
                state = "TRACKING_UNCERTAIN"
            self.tracks = self.history.update(rows, now, self.H, c)
            state = visibility(state, self.tracks, self.road, c)
            if state == "CLEAR" and self.history.unresolved:
                state = "TRACKING_UNCERTAIN"
        else:
            self.tracks = []
        self.r = assess(self.tracks, self.zone, state, self.unit, c)
        if frame is not None and unexplained and not self.tracks:
            self.r["reason"] += (
                " No tracked vehicles during camera warm-up or recent image change."
            )
        self.image = self.overlay(frame) if frame is not None else None
        self.logger.save(self.r, self.meta, self.tracks, self.image, c["database"], c)
        return self.r

    def overlay(self, frame: np.ndarray) -> np.ndarray:
        out = draw(frame, self.road)
        inv = np.linalg.inv(self.H) if self.H is not None else None
        for t in self.tracks:
            x, y, r, b = map(int, t["box"])
            color = (62, 175, 255) if t["age"] else (184, 236, 64)
            if not t["age"]:
                cv2.rectangle(out, (x, y), (r, b), color, 2)
            cv2.putText(
                out,
                ("#%d " % t["id"]) + t["class"] + (" lost" if t["age"] else ""),
                (x, max(16, y - 6)),
                0,
                0.51,
                color,
                2,
                cv2.LINE_AA,
            )
            for points, col in [
                (np.array(t["obs"])[:, 1:], (245, 162, 83)),
                (t["path"], color),
            ]:
                pts = np.int32(project(points, inv).clip(-100000, 100000))
                cv2.polylines(out, [pts], False, col, 2, cv2.LINE_AA)
            for p in pts[:: max(1, round(1 / self.c["step"]))]:
                cv2.circle(out, p, 4, color, -1)
        return out
