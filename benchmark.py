"""Run a sparse, independently annotated fixed-camera traffic benchmark."""

import hashlib, json, sys, time, platform
from pathlib import Path
from tempfile import TemporaryDirectory
import yaml
from main import Pipeline
from src.video.feed import Feed
from evaluate import overlap, ratio

# Zero-based frames, manual boxes on 240 x 135 contact sheet tiles. Other
# multiples of ten in this clip were inspected and contain no vehicles.
BOXES = {
    60: [(1, 89, 104, 150, 135)],
    70: [(1, 85, 59, 149, 135)],
    80: [(1, 85, 22, 136, 104)],
    90: [(1, 86, 0, 128, 58)],
    100: [(1, 89, 0, 124, 22)],
    190: [(2, 44, 0, 83, 36), (3, 103, 116, 154, 135)],
    200: [(2, 34, 0, 81, 81), (3, 98, 68, 154, 135)],
    210: [(2, 24, 36, 77, 135), (3, 98, 29, 147, 114)],
    220: [(2, 21, 83, 73, 135), (3, 96, 0, 141, 67)],
    230: [(3, 97, 0, 134, 30)],
    320: [(4, 57, 0, 102, 27)],
    330: [(4, 43, 5, 98, 97)],
    340: [(4, 31, 69, 95, 135)],
}


HIGHWAY = {
    0: [(1, 303, 154, 353, 186), (2, 377, 153, 446, 186)],
    7: [(1, 304, 154, 353, 186), (2, 380, 153, 451, 187)],
    14: [(1, 304, 153, 353, 185), (2, 383, 152, 456, 187)],
    21: [(1, 305, 154, 354, 186), (2, 386, 152, 462, 188)],
    28: [(1, 305, 153, 353, 185), (2, 389, 151, 467, 188)],
    37: [(1, 306, 154, 353, 186), (2, 394, 152, 474, 189)],
}


def run(path: Path) -> dict:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    highway = (
        digest == "6d809d2bc58d837b2a7c53e6da5c75f4476dac64370c0adc245107b592853aa8"
    )
    count = 38 if highway else 377
    source = (
        "Udacity CarND-Vehicle-Detection/test_video.mp4"
        if highway
        else "Intel sample-videos/car-detection.mp4"
    )
    if (
        not highway
        and digest != "d31e0ebf194cc16e50eea784e7c3b0b1bb7976a4fb9b3fec26cb92a6704cca34"
    ):
        raise ValueError("Unrecognized clip. See docs/benchmarks.md")
    c = yaml.safe_load(Path("config.yaml").read_text())
    feed = Feed(str(path), c)
    gt = pred = matched = links = same = 0
    prev = {}
    detail = []
    try:
        with TemporaryDirectory() as tmp:
            p = Pipeline(
                dict(c, database=str(Path(tmp) / "bench.db")), {}, "Intel", "A"
            )
            p.logger.directory = Path(tmp)
            start = time.perf_counter()
            for i in range(count):
                frame, rows, t = feed.read()
                p.process(frame, rows, t)
                if i not in HIGHWAY if highway else i % 10:
                    continue
                truth = HIGHWAY[i] if highway else BOXES.get(i, [])
                if highway:
                    rows = [r for r in rows if r[3][2] - r[3][0] >= 90]
                gt += len(truth)
                pred += len(rows)
                current = {}
                used = set()
                for k, *box in truth:
                    scores = [
                        (
                            overlap(
                                [x * (1280 / 480 if highway else 3.2) for x in box], b
                            ),
                            j,
                        )
                        for j, label, _, b in rows
                        if label == "car" and j not in used
                    ]
                    iou, j = max(scores, default=(0, None))
                    if iou >= 0.5:
                        matched += 1
                        used.add(j)
                        current[k] = j
                        if k in prev:
                            links += 1
                            same += int(prev[k] == j)
                prev = current
                detail.append(
                    dict(
                        frame=i,
                        status=p.r["level"],
                        truth=len(truth),
                        predicted=len(rows),
                        matches=current,
                    )
                )
            duration = time.perf_counter() - start
            return dict(
                source=source,
                sha256=digest,
                platform=platform.system(),
                device=c["device"],
                model=c["model"],
                resolution=c["resolution"],
                confidence=c["confidence"],
                frames=count,
                seconds=duration,
                processing_fps=count / duration,
                annotated_frames=len(detail),
                truth_boxes=gt,
                predicted_boxes=pred,
                matched=matched,
                precision=ratio(matched, pred),
                recall=ratio(matched, gt),
                consistent_links=same,
                matched_links=links,
                id_consistency=ratio(same, links),
                forecast_coordinate_mae_px=ratio(p.history.error, p.history.count),
                forecast_comparisons=p.history.count,
                detail=detail,
            )
    finally:
        feed.close()


if __name__ == "__main__":
    report = run(Path(sys.argv[1]))
    Path(
        "reports/highway.json" if report["frames"] == 38 else "reports/traffic.json"
    ).write_text(json.dumps(report, indent=2))
    print({k: v for k, v in report.items() if k != "detail"})
