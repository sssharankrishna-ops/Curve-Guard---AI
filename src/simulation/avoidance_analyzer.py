def change(before: str, after: str) -> str:
    levels = ["SAFE", "WARNING", "CRITICAL"]
    if "UNCERTAIN" in (before, after):
        return "Inconclusive"
    delta = levels.index(after) - levels.index(before)
    return (
        "Lower modeled risk"
        if delta < 0
        else "Higher modeled risk"
        if delta
        else "Same category"
    )
