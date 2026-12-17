import yaml

from evaluate import score, synthetic
from main import Pipeline
from src.database.event_repository import events
from src.video.demo import ROAD, demo


def test_cases():
    c = yaml.safe_load(open("config.yaml"))
    assert synthetic(c)["classification"]["exact"] == 1
    assert score([("SAFE", "WARNING")])["false_alarm_frames"] == 1


def test_session(tmp_path):
    c = dict(yaml.safe_load(open("config.yaml")), database=str(tmp_path / "test.db"))
    p = Pipeline(c, ROAD, "Demo", "A")
    p.logger.directory = tmp_path
    for i in range(31):
        p.process(*demo(i / 10), i / 10)
    assert p.history.count > 0 and p.history.error < 1
    assert p.r["level"] == "CRITICAL"
    d = events(c["database"])
    assert (d.level == "CRITICAL").sum() == 1
    p.process(demo(3)[0], [], 3.1)
    assert p.r["level"] != "SAFE"
    p.process(demo(3)[0], [], 6.0)
    assert p.r["level"] == "UNCERTAIN"
    p.process(None, [], 7.0)
    assert p.r["state"] == "CAMERA_FAILURE" and not p.tracks


def test_metric_exclusion(tmp_path):
    from src.database.event_repository import counts_for

    c = dict(yaml.safe_load(open("config.yaml")), database=str(tmp_path / "test.db"))
    p = Pipeline(
        c,
        dict(
            metric=True,
            width=10,
            length=10,
            corners=[[0, 0], [200, 0], [200, 300], [0, 300]],
        ),
        "Demo",
        "A",
    )
    p.logger.directory = tmp_path
    p.process(*demo(0), 0)
    assert len(p.tracks) == 1 and p.unit == "m" and p.r["level"] == "UNCERTAIN"
    assert counts_for(c["database"], p.meta) == {"UNCERTAIN": 1}
