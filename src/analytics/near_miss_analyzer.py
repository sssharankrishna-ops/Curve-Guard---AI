import pandas as pd


def risks(df: pd.DataFrame) -> pd.DataFrame:
    """Separate warnings from uncertainty and group by UTC hour."""
    d = df[df.level.isin(["WARNING", "CRITICAL"])].copy()
    d["hour"] = d.timestamp.str[11:13]
    d["severity"] = d.level.map({"WARNING": 1, "CRITICAL": 2})
    return d
