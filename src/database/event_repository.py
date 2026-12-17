import json
import sqlite3
from contextlib import closing

import pandas as pd


def events(db: str, event: dict | None = None) -> pd.DataFrame | None:
    """Commit individual episodes and close each local connection."""
    with closing(sqlite3.connect(db, timeout=5)) as con:
        con.execute(
            "CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY,payload TEXT)"
        )
        if event is not None:
            con.execute(
                "INSERT INTO events(payload) VALUES(?)",
                (json.dumps(event, default=float),),
            )
            con.commit()
        else:
            return pd.DataFrame(
                [
                    dict(json.loads(row), event=i)
                    for i, row in con.execute("SELECT * FROM events ORDER BY id DESC")
                ]
            )


def counts_for(db: str, meta: dict) -> dict:
    """Fetch only aggregate counters for the command centre."""
    with closing(sqlite3.connect(db)) as con:
        con.execute(
            "CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY,payload TEXT)"
        )
        return dict(
            con.execute(
                """SELECT json_extract(payload,'$.level'), count(*)
            FROM events WHERE json_extract(payload,'$.source')=?
            AND json_extract(payload,'$.road')=? AND json_extract(payload,'$.camera')=?
            GROUP BY 1""",
                (meta["source"], meta["road"], meta["camera"]),
            )
        )
