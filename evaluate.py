"""Reproducible fixtures and optional frame-by-frame annotated video evaluation."""

import argparse
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment

from main import Pipeline
from src.geometry.conflict_zone import entry
from src.intelligence.occlusion_analyzer import visibility
from src.intelligence.risk_reasoner import assess
from src.intelligence.visibility_monitor import quality
from src.prediction.trajectory_forecaster import forecast
from src.video.feed import Feed


def ratio(a: float, b: float):
    return a / b if b else None


def mean(x: list):
    return float(np.mean(x)) if x else None


def score(pairs: list) -> dict:
    """Binary conflict metrics, plus separate exact four-way accuracy."""
    pos = {"WARNING", "CRITICAL"}
    tp = sum(y in pos and p in pos for y, p in pairs)
    fp = sum(y not in pos and p in pos for y, p in pairs)
    fn = sum(y in pos and p not in pos for y, p in pairs)
    return dict(
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
        f1=ratio(2 * tp, 2 * tp + fp + fn),
        false_alarm_frames=fp,
        exact=mean([y == p for y, p in pairs]),
    )


def synthetic(c: dict) -> dict:
    cases = json.loads(Path("data/scenarios/CURVEGUARD-RISK.json").read_text())
    c = dict(c, radius_px=2.0, motion="Acceleration")
    ts = np.arange(51) * 0.1
    zone = [[99, 99], [101, 99], [101, 101], [99, 101]]
    errors = []
    etas = []
    pairs = []
    details = {}
    image = np.random.default_rng(1).integers(80, 210, (240, 240, 3), dtype=np.uint8)
    start = time.perf_counter()
    for case in cases:
        tracks = []
        frame = (
            None if case.get("failure") else image * 0 if case.get("dark") else image
        )
        for i in range(2 if frame is not None else 0):

            def truth(t):
                if i == 0:
                    return [70 + 10 * t - 0.5 * case.get("brake", 0) * t * t, 100]
                if "y" in case:
                    return [70 + 10 * t, 100 + case["y"]]
                return [100, 70 + 10 * t - case["offset"]]

            history = [(t, *truth(t)) for t in np.arange(-10, 1) / 10]
            path, _, _ = forecast(history, ts, c["motion"])
            actual = np.array([truth(t) for t in ts])
            errors.extend(
                abs(actual[[10, 20, 30, 50]] - path[[10, 20, 30, 50]]).ravel()
            )
            eta = entry(zone, path, 0.1)
            observed = entry(zone, actual, 0.1)
            if eta is not None and observed is not None:
                etas.append(abs(eta - observed))
            tracks.append(
                dict(
                    id=i,
                    n=11,
                    path=path,
                    support=1.0,
                    age=0.2 if i and case.get("lost") else 0,
                    pixel=truth(0),
                    box=(0, 0, 1, 1),
                    **{"class": case.get("type", "car") if i else "car"},
                )
            )
        state = visibility(
            quality(frame, c), tracks, {"blind": zone} if case.get("blind") else {}, c
        )
        result = assess(tracks, zone, state, "px", c)
        pairs.append((case["expected"], result["level"]))
        details[case["name"]] = pairs[-1]
    return dict(
        source="Synthetic mathematical fixtures",
        cases=details,
        classification=score(pairs),
        coordinate_mae_px=mean(errors),
        eta_mae_seconds=mean(etas),
        matched_etas=len(etas),
        cases_per_second=len(cases) / (time.perf_counter() - start),
    )


def overlap(a: list, b: list) -> float:
    x, y, r, d = a
    l, u, w, h = b
    inter = max(0, min(r, w) - max(x, l)) * max(0, min(d, h) - max(y, u))
    return inter / max(1, (r - x) * (d - y) + (w - l) * (h - u) - inter)


def recorded(path: str, labels: dict, c: dict) -> dict:
    """One annotation per decoded frame. Track IDs in labels must be stable."""
    feed = Feed(path, c)
    tp = pred = gt = same = links = 0
    pairs = []
    previous = {}
    etas = []
    leads = {}
    try:
        with TemporaryDirectory() as tmp:
            p = Pipeline(
                dict(c, database=str(Path(tmp) / "evaluation.db")),
                labels.get("road", {}),
                "Evaluation",
                "A",
            )
            p.logger.directory = Path(tmp)
            start = time.perf_counter()
            for item in labels["frames"]:
                image, rows, t = feed.read()
                result = p.process(image, rows, t)
                pairs.append((item["level"], result["level"]))
                if (
                    "conflict_s" in item
                    and result["hits"]
                    and item["level"] in ("WARNING", "CRITICAL")
                    and t <= item["conflict_s"]
                ):
                    leads.setdefault(item["conflict_s"], item["conflict_s"] - t)
                boxes = item["objects"]
                gt += len(boxes)
                pred += len(rows)
                current = {}
                if boxes and rows:
                    sims = np.array(
                        [
                            [
                                overlap(b["box"], r[3]) if b["class"] == r[1] else 0
                                for r in rows
                            ]
                            for b in boxes
                        ]
                    )
                    for i, j in zip(
                        *linear_sum_assignment(
                            -(sims + (sims >= 0.5) * max(sims.shape))
                        )
                    ):
                        if sims[i, j] < 0.5:
                            continue
                        tp += 1
                        b = boxes[i]
                        key = b["id"]
                        track = rows[j][0]
                        if key in previous:
                            links += 1
                            same += int(previous[key] == track)
                        current[key] = track
                        eta = result["eta"].get(track)
                        if eta is not None and b.get("eta") is not None:
                            etas.append(abs(eta - b["eta"]))
                previous = current
            duration = time.perf_counter() - start
            return dict(
                source="Recorded annotated frames",
                frames=len(pairs),
                fps=len(pairs) / duration,
                tracked_detection_precision=ratio(tp, pred),
                tracked_detection_recall=ratio(tp, gt),
                adjacent_id_consistency=ratio(same, links),
                classification=score(pairs),
                forecast_coordinate_mae=ratio(p.history.error, p.history.count),
                unit=p.unit,
                eta_mae_s=mean(etas),
                matched_etas=len(etas),
                mean_warning_lead_s=mean(list(leads.values())),
            )
    finally:
        feed.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video")
    parser.add_argument("--labels", type=Path)
    args = parser.parse_args()
    c = yaml.safe_load(Path("config.yaml").read_text())
    if bool(args.video) != bool(args.labels):
        parser.error("Provide both --video and --labels")
    report = (
        recorded(args.video, json.loads(args.labels.read_text()), c)
        if args.video
        else synthetic(c)
    )
    print(json.dumps(report, indent=2))
    Path("reports", ("recorded" if args.video else "synthetic") + ".json").write_text(
        json.dumps(report, indent=2)
    )
