from itertools import combinations

from src.geometry.conflict_zone import entry
from src.prediction.intersection_detector import encounter

from .explainable_risk import explain


def assess(tracks: list, zone: list, state: str, unit: str, c: dict) -> dict:
    """Compare both zone arrivals and spatial conflicts."""
    eta = {t["id"]: entry(zone, t["path"], c["step"]) for t in tracks}
    hits = []
    for a, b in combinations(tracks, 2):
        if min(a["n"], b["n"]) < c["min_history"]:
            continue
        pair = [a["id"], b["id"]]
        times = [eta[i] for i in pair]
        h = encounter(a["path"], b["path"], c["radius_" + unit], c["step"])
        if None not in times and (not h or abs(times[0] - times[1]) <= h["gap"]):
            h = dict(
                at=times,
                point=a["path"][round(times[0] / c["step"])].tolist(),
                gap=abs(times[0] - times[1]),
                kind="zone entry",
            )
        if h and h["gap"] <= c["warning"]:
            h.update(
                ids=pair,
                heavy=any(t["class"] in ("truck", "bus") for t in (a, b)),
                support=min(a["support"], b["support"]),
            )
            hits.append(h)
    hits.sort(key=lambda h: (h["gap"], max(h["at"])))
    best = hits[0] if hits else None
    level = (
        ("CRITICAL" if best["gap"] <= c["critical"] else "WARNING")
        if best
        else "SAFE"
        if state == "CLEAR"
        else "UNCERTAIN"
    )
    return dict(level=level, hits=hits, eta=eta, state=state, **explain(best, state))
