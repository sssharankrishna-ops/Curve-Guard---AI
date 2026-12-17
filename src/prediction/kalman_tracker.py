import numpy as np


def filter_cv(t: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Constant velocity state with independent position observations."""
    x = np.r_[p[0], (p[1] - p[0]) / (t[1] - t[0])]
    P = np.eye(4) * 10
    for dt, z in zip(np.diff(t), p[1:]):
        F = np.eye(4)
        F[:2, 2:] = np.eye(2) * dt
        x = F @ x
        P = F @ P @ F.T + np.diag([dt**2] * 2 + [dt] * 2)
        K = P[:, :2] @ np.linalg.inv(P[:2, :2] + np.eye(2))
        x += K @ (z - x[:2])
        P -= K @ P[:2]
    return x
