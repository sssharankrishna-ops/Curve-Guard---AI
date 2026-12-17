def confidence(score: float, n: int, age: float, c: dict) -> float:
    """Support score only, not a probability."""
    return score * min(1, n / c["min_history"]) * max(0, 1 - age / c["lost_seconds"])
