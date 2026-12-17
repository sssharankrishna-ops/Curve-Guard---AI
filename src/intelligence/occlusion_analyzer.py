def visibility(state: str, tracks: list, road: dict, c: dict) -> str:
    """Check image-space evidence before making visibility inferences."""
    if state != "CLEAR":
        return state
    for t in tracks:
        x, y = t["pixel"]
        for b in tracks:
            if b["id"] == t["id"] or b["age"] or b["class"] not in ("bus", "truck"):
                continue
            l, u, r, d = b["box"]
            if l <= x <= r and u <= y <= d:
                return "PARTIALLY_OCCLUDED"
    if len(road.get("blind", [])) >= 3:
        return "PARTIALLY_OCCLUDED"
    if any(
        t["age"] or t["support"] < c["weak"] or t["n"] < c["min_history"]
        for t in tracks
    ):
        return "TRACKING_UNCERTAIN"
    return state
