import numpy as np
import pytest

from src.geometry.calibration import matrix
from src.geometry.conflict_zone import entry
from src.geometry.perspective import bird, project
from src.geometry.road_mapper import draw


def test_plane():
    p = [[0, 0], [100, 0], [90, 90], [0, 90]]
    H = matrix(p, 5, 10)
    assert np.allclose(project(p, H)[2], [5, 10])
    assert entry(p, [(-1, 1), (2, 3)], 0.1) == 0.1
    assert bird(draw(np.zeros((100, 100, 3), np.uint8), dict(zone=p)), H, 5, 10).any()
    with pytest.raises(ValueError):
        matrix(p[::-1], 1, 1)


from src.prediction.intersection_detector import encounter
from src.prediction.trajectory_forecaster import forecast


@pytest.mark.parametrize("model", ["Linear", "Acceleration", "Kalman"])
def test_motion(model):
    p, v, a = forecast([(i, i, 0) for i in range(5)], np.arange(6), model)
    assert np.allclose(p[-1], [9, 0])
    assert encounter(p, [[6, 2], [6, 1], [6, 0]], 0.1, 1)["gap"] == 0


import yaml

from src.intelligence.occlusion_analyzer import visibility
from src.intelligence.uncertainty_estimator import confidence
from src.intelligence.visibility_monitor import quality

c = yaml.safe_load(open("config.yaml"))


def test_quality():
    assert quality(None, c) == "CAMERA_FAILURE"
    assert quality(np.zeros((8, 8, 3), np.uint8), c) == "LOW_VISIBILITY"
    t = dict(id=1, pixel=(5, 5), age=1)
    assert visibility("CLEAR", [t], {}, c) == "TRACKING_UNCERTAIN"
    assert (
        visibility(
            "CLEAR", [t, dict(id=2, age=0, box=(0, 0, 8, 9), **{"class": "bus"})], {}, c
        )
        == "PARTIALLY_OCCLUDED"
    )
    assert confidence(0.9, 5, 2, c) == 0


from src.simulation.avoidance_analyzer import change
from src.simulation.scenario_engine import alternate


def test_braking():
    t = dict(id=1, path=np.zeros((51, 2)), v=np.array([4, 0]))
    assert alternate([t], 1, c, 1, -2)[0]["path"][-1, 0] == pytest.approx(8.8)
    assert not t["path"].any()
    assert change("CRITICAL", "UNCERTAIN") == "Inconclusive"


from src.analytics.blackspot_detector import rank
from src.analytics.near_miss_analyzer import risks
from src.analytics.risk_heatmap import heatmap
from src.database.event_repository import events


def test_db(tmp_path):
    db = str(tmp_path / "log")
    for i in range(5):
        events(
            db, dict(x=i, y=1, unit="px", timestamp="2026-01-01T13:00", level="WARNING")
        )
    d = risks(events(db))
    assert rank(d, c).score.iloc[0] == 5 and heatmap(d).data
    assert rank(d[:2], c).empty


from src.advisory.speed_advisor import advice
from src.intelligence.risk_reasoner import assess


def test_reason():
    assert not advice(10, 5, "px", c)
    assert advice(10, 5, "m", c)["illustrative reduction m/s"] > 0
    assert assess([], [], "CAMERA_FAILURE", "px", c)["level"] == "UNCERTAIN"
    tracks = [
        dict(id=i, n=6, path=np.zeros((2, 2)), support=0.8, **{"class": "bus"})
        for i in range(2)
    ]
    r = assess(tracks, [], "CLEAR", "px", c)
    assert r["level"] == "CRITICAL" and "bus" in r["reason"]
