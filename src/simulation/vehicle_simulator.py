import numpy as np


def simulate(
    origin: np.ndarray,
    v: np.ndarray,
    t: np.ndarray,
    factor: float,
    a: float,
    delay: float,
) -> np.ndarray:
    """Change initial speed, coast during reaction, then accelerate without reversal."""
    speed = np.linalg.norm(v)
    if not speed:
        return np.tile(origin, (len(t), 1))
    s = speed * factor
    u = np.maximum(t - delay, 0)
    if a < 0:
        u = np.minimum(u, s / -a)
    distance = s * (np.minimum(t, delay) + u) + 0.5 * a * u * u
    return origin + distance[:, None] * v / speed
