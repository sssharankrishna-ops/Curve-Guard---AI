import numpy as np

from .kalman_tracker import filter_cv


def forecast(history: list, times: np.ndarray, model: str) -> tuple:
    """Fit timestamped positions. Times are offsets from the latest sample."""
    samples = np.asarray(history)
    t = samples[:, 0] - samples[-1, 0]
    p = samples[:, 1:]
    if len(t) < 2:
        return np.repeat(p, times.size, axis=0), np.zeros(2), np.zeros(2)
    a = np.zeros(2)
    if len(t) >= 4:
        half, v, x = np.polyfit(t, p, 2)
        a = 2 * half
    if model == "Kalman":
        state = filter_cv(t, p)
        x, v = state[:2], state[2:]
    elif model == "Linear" or len(t) < 4:
        v, x = np.polyfit(t, p, 1)
    u = times[:, None]
    return x + u * v + (0.5 * a * u * u if model == "Acceleration" else 0), v, a
