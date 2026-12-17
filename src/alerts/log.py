import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from src.database.event_repository import events
from src.intelligence.explainable_risk import explain


class Logger:
    """Capture episode transitions, independently for each interacting pair."""

    def __init__(self):
        self.active = set()
        self.directory = Path("data/processed")

    def save(self, r: dict, meta: dict, tracks: list, image, db: str, c: dict):
        current = set()
        for h in r["hits"] + ([None] if r["state"] != "CLEAR" else []):
            level = (
                ("CRITICAL" if h["gap"] <= c["critical"] else "WARNING")
                if h
                else "UNCERTAIN"
            )
            key = (level, r["state"], tuple(sorted(h["ids"])) if h else ())
            current.add(key)
            if key in self.active:
                continue
            evidence = ""
            if image is not None:
                path = self.directory / (uuid4().hex + ".jpg")
                if cv2.imwrite(str(path), image):
                    evidence = str(path)
            movement = [
                (
                    t["id"],
                    t["class"],
                    round(float(np.linalg.norm(t["v"])), 2),
                    round(t["support"], 2),
                )
                for t in tracks
            ]
            x, y = h["point"] if h else (None, None)
            events(
                db,
                dict(
                    **meta,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    level=level,
                    state=r["state"],
                    x=x,
                    y=y,
                    movement=json.dumps(movement),
                    support=h["support"] if h else None,
                    evidence=evidence,
                    **explain(h, r["state"]),
                ),
            )
        self.active = current
