"""Local-only camera diagnostic. No images or vehicle identities are retained."""

import argparse
import json
import platform
import time
from pathlib import Path

import yaml

from src.intelligence.visibility_monitor import quality
from src.video.feed import Feed


def probe(index: int, frames: int = 30) -> dict:
    c = yaml.safe_load(Path("config.yaml").read_text())
    info = dict(
        system=platform.platform(),
        camera=index,
        model=c["model"],
        status="UNCERTAIN",
        frames=0,
    )
    feed = None
    try:
        feed = Feed(index, c)
        states = {}
        start = time.perf_counter()
        for _ in range(frames):
            frame, rows, _ = feed.read()
            state = quality(frame, c)
            states[state] = states.get(state, 0) + 1
            info.update(
                frames=info["frames"] + 1,
                dimensions=list(frame.shape[:2]),
                quality=states,
            )
        info.update(
            status="CAPTURE_OK", processing_fps=frames / (time.perf_counter() - start)
        )
    except Exception as e:
        info.update(error=str(e))
    finally:
        if feed:
            feed.close()
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, default=0)
    result = probe(parser.parse_args().index)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/camera.json").write_text(json.dumps(result, indent=2))
    print(result)
    raise SystemExit(int(result["status"] != "CAPTURE_OK"))
