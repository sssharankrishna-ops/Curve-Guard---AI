import numpy as np
import pytest

import camera_check
from src.video import feed


@pytest.mark.parametrize("mode", ["no_device", "drop", "clear"])
def test_device_paths(monkeypatch, mode):
    class Capture:
        closed = False
        reads = 0

        def isOpened(self):
            return mode != "no_device"

        def get(self, key):
            return 0

        def read(self):
            self.reads += 1
            if mode == "drop" and self.reads > 1:
                return False, None
            return True, np.random.default_rng(self.reads).integers(
                0, 255, (40, 60, 3), dtype=np.uint8
            )

        def release(self):
            self.closed = True

    cap = Capture()
    monkeypatch.setattr(feed.cv2, "VideoCapture", lambda i: cap)
    monkeypatch.setattr(feed, "Detector", lambda c: lambda frame: [])
    info = camera_check.probe(0, 3)
    assert info["frames"] == {"no_device": 0, "drop": 1, "clear": 3}[mode]
    assert info["status"] == ("CAPTURE_OK" if mode == "clear" else "UNCERTAIN")
    assert cap.closed


def test_motion_guard():
    from src.intelligence.visibility_monitor import MotionGuard
    import yaml

    config = yaml.safe_load(open("config.yaml"))
    g = MotionGuard()
    scene = np.zeros((180, 320, 3), np.uint8)
    assert g.check(scene, [], 0, config)
    assert not g.check(scene, [], 2, config)
    scene[10:70, 10:45] = 200
    assert g.check(scene, [], 3, config)
    assert g.check(scene, [], 3.5, config)
    assert not g.check(scene, [], 5, config)
