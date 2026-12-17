from math import sqrt


def advice(v: float, d: float, unit: str, c: dict) -> dict:
    """Level road with constant adhesion after reaction."""
    if unit != "m":
        return {}
    a = 9.81 * c["friction"]
    r = c["reaction"]
    limit = sqrt((a * r) ** 2 + 2 * a * d) - a * r
    return {
        "available m": d,
        "speed m/s": v,
        "stop m": v * r + v * v / (2 * a),
        "illustrative reduction m/s": max(0, v - limit),
        "80% speed stop m": 0.8 * v * r + (0.8 * v) ** 2 / (2 * a),
    }
