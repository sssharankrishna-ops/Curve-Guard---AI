def explain(hit: dict | None, state: str) -> dict:
    reasons = []
    if hit:
        reasons.append(
            f"Tracks {hit['ids']} · {hit['kind']} · sampled times {hit['at'][0]:.2f} and {hit['at'][1]:.2f} s · gap {hit['gap']:.2f} s."
        )
        if hit.get("heavy"):
            reasons.append("A bus or truck is in this pair.")
    if state != "CLEAR":
        reasons.append(
            state.replace("_", " ").title()
            + ". Visibility or track coverage is limited. Hidden traffic is unconfirmed."
        )
    return dict(
        reason=" ".join(reasons) or "No modeled interaction within the threshold.",
        action="Review the frame and compare slower approaches."
        if hit
        else "Check camera and track continuity."
        if state != "CLEAR"
        else "Continue monitoring.",
    )
