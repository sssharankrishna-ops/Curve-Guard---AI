import numpy as np

from .vehicle_simulator import simulate


def alternate(tracks: list, key: int, c: dict, factor: float, a: float) -> list:
    """Keep the other trajectories fixed."""
    result = [dict(t) for t in tracks]
    for t in result:
        if t["id"] == key:
            t["path"] = simulate(
                t["path"][0],
                t["v"],
                np.arange(len(t["path"])) * c["step"],
                factor,
                a,
                c["reaction"],
            )
            t["v"] = t["v"] * factor
    return result
