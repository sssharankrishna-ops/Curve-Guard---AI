import pandas as pd
from sklearn.cluster import DBSCAN


def rank(d: pd.DataFrame, c: dict) -> pd.DataFrame:
    """Input must share a coordinate system and provenance."""
    if len(d) < c["cluster_min"]:
        return pd.DataFrame()
    d = d.copy()
    d["segment"] = DBSCAN(
        eps=c["cluster_" + d.unit.iloc[0]], min_samples=c["cluster_min"]
    ).fit_predict(d[["x", "y"]])
    return (
        d[d.segment >= 0]
        .groupby("segment")
        .agg(
            events=("level", "size"),
            score=("severity", "sum"),
            x=("x", "mean"),
            y=("y", "mean"),
            peak_hour=("hour", lambda h: h.mode()[0]),
        )
        .sort_values("score", ascending=False)
    )
