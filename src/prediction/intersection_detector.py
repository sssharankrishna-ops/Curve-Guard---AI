import numpy as np
from scipy.spatial.distance import cdist


def encounter(a: np.ndarray, b: np.ndarray, radius: float, dt: float) -> dict | None:
    """Minimum time gap among all close path pairs, including parallel merges."""
    a, b = np.asarray(a), np.asarray(b)
    d = cdist(a, b)
    i, j = np.where(d <= radius)
    if not len(i):
        return None
    k = np.lexsort((d[i, j], np.abs(i - j)))[0]
    x, y = i[k], j[k]
    u, v = a[-1] - a[0], b[-1] - b[0]
    cos = u @ v / max(1e-9, np.linalg.norm(u) * np.linalg.norm(v))
    return dict(
        gap=float(abs(x - y) * dt),
        at=[float(x * dt), float(y * dt)],
        point=((a[x] + b[y]) / 2).tolist(),
        kind="parallel / merge"
        if cos > 0.7
        else "opposing"
        if cos < -0.7
        else "crossing / proximity",
    )
