import os

import cv2
import pytest
import yaml

from src.video.feed import Feed


@pytest.mark.skipif(
    not os.getenv("BUS_IMAGE"), reason="Set BUS_IMAGE to Ultralytics bus.jpg"
)
def test_independent(tmp_path):
    frame = cv2.imread(os.environ["BUS_IMAGE"])
    path = str(tmp_path / "test.avi")
    writer = cv2.VideoWriter(
        path, cv2.VideoWriter_fourcc(*"MJPG"), 10, frame.shape[1::-1]
    )
    for i in range(6):
        writer.write(frame)
    writer.release()
    c = yaml.safe_load(open("config.yaml"))
    a, b = Feed(path, c), Feed(path, c)
    try:
        assert a.detector.model is not b.detector.model
        for i in range(6):
            for feed in (a, b):
                _, rows, t = feed.read()
                assert any(r[:2] == (1, "bus") for r in rows) and t == i / 10
        assert (
            a.detector.model.predictor.trackers[0]
            is not b.detector.model.predictor.trackers[0]
        )
        with pytest.raises(EOFError):
            a.read()
    finally:
        a.close()
        b.close()
    from evaluate import recorded

    labels = {
        "frames": [
            dict(
                level="UNCERTAIN" if i < 2 else "SAFE",
                objects=[{"class": "bus", "id": "bus", "box": [20, 225, 805, 750]}],
            )
            for i in range(6)
        ]
    }
    metrics = recorded(path, labels, c)
    assert (
        metrics["tracked_detection_recall"] == 1
        and metrics["adjacent_id_consistency"] == 1
    )
