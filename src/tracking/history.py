import numpy as np

from src.geometry.perspective import project
from src.intelligence.uncertainty_estimator import confidence
from src.prediction.trajectory_forecaster import forecast


class History:
    """Expire stale identities, preserve a loss flag and score matured forecasts."""

    def __init__(self):
        self.items = {}
        self.total = 0
        self.unresolved = False
        self.error = 0.0
        self.count = 0

    def update(self, rows: list, now: float, H, c: dict) -> list:
        for i, t in list(self.items.items()):
            if now - t["obs"][-1][0] > c["lost_seconds"]:
                del self.items[i]
                self.unresolved = True
        for i, label, score, box in rows:
            if i not in self.items:
                self.total += 1
                self.items[i] = dict(id=i, obs=[], pending=[])
            t = self.items[i]
            p = [(box[0] + box[2]) / 2, box[3]]
            z = project([p], H)[0]
            for due, pred in t["pending"]:
                if 0 <= now - due <= c["step"]:
                    self.error += abs(z - pred).mean()
                    self.count += 1
            t["pending"] = [pair for pair in t["pending"] if pair[0] > now]
            t["obs"] = (t["obs"] + [(now, *z)])[-24:]
            t.update(pixel=p, box=box, score=score, **{"class": label})
        times = np.arange(round(c["horizon"] / c["step"]) + 1) * c["step"]
        for t in self.items.values():
            obs = t["obs"]
            age = now - obs[-1][0]
            path, v, a = forecast(obs, times + age, c["motion"])
            t.update(
                age=age,
                n=len(obs),
                support=confidence(t["score"], len(obs), age, c),
                path=path,
                v=v,
                a=a,
            )
            if not age and len(obs) >= c["min_history"]:
                for h in (1, 2, 3, 5):
                    if h <= c["horizon"]:
                        t["pending"].append((now + h, path[round(h / c["step"])]))
        return list(self.items.values())
