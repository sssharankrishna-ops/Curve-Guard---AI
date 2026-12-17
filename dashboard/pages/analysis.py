from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.advisory.speed_advisor import advice
from src.analytics.blackspot_detector import rank
from src.analytics.near_miss_analyzer import risks
from src.analytics.risk_heatmap import heatmap
from src.intelligence.risk_reasoner import assess
from src.simulation.avoidance_analyzer import change
from src.simulation.scenario_engine import alternate


def chart(tracks: list, c: dict, other=None):
    rows = []
    for label, group in [("Forecast", tracks), ("Alternative", other or [])]:
        for t in group:
            for i, (x, y) in enumerate(t["path"]):
                rows.append(
                    dict(
                        track=str(t["id"]), x=x, y=y, seconds=i * c["step"], model=label
                    )
                )
    fig = px.line(
        pd.DataFrame(rows),
        x="x",
        y="y",
        color="track",
        line_dash="model",
        hover_data=["seconds"],
        markers=True,
        color_discrete_sequence=["#52ddc6", "#ffb260", "#77aaf9"],
    )
    fig.update_yaxes(autorange="reversed", scaleanchor="x")
    st.plotly_chart(fig)


def analysis(p, simulate: bool):
    c = p.c
    st.caption(
        f"{p.meta['source']} · {p.unit} · {p.r['state']} · {c['motion']} · {c['horizon']} s horizon"
    )
    if not p.tracks:
        st.info("No tracks available.")
        return
    if simulate:
        ids = {v["id"]: v for v in p.tracks}
        chosen = st.selectbox(
            "Vehicle", list(ids), format_func=lambda i: f"#{i} · {ids[i]['class']}"
        )
        t = ids[chosen]
        factor = st.slider("Initial speed (%)", 0, 150, 100) / 100
        a = st.number_input(
            f"Acceleration ({p.unit}/s²)",
            -1000.0,
            1000.0,
            -3.0 if p.unit == "m" else -25.0,
        )
        other = alternate(p.tracks, t["id"], c, factor, a)
        r = assess(other, p.zone, p.r["state"], p.unit, c)
        st.subheader(
            f"{p.r['level']} → {r['level']}  ·  {change(p.r['level'], r['level'])}"
        )
        st.write(r["reason"])
        st.caption(
            f"Straight heading, {c['reaction']} s coasting then constant acceleration to zero speed or horizon. Other paths fixed. Proximity ≤ {c['radius_' + p.unit]} {p.unit} or shared zone entry. Critical gap ≤ {c['critical']} s, warning ≤ {c['warning']} s. No guarantee of prevention."
        )
        st.table(
            pd.DataFrame(
                {"Before ETA (s)": p.r["eta"], "Alternative ETA (s)": r["eta"]}
            )
        )
        chart(p.tracks, c, other)
    else:
        st.write(p.r["reason"])
        h = p.history
        if h.count:
            st.caption(
                f"Matured forecast coordinate MAE · {h.error / h.count:.2f} {p.unit} over {h.count} comparisons"
            )
        chart(p.tracks, c)
        rows = []
        for t in p.tracks:
            for sec in [1, 2, 3, 5]:
                if sec <= c["horizon"]:
                    x, y = t["path"][round(sec / c["step"])]
                    rows.append(
                        dict(
                            ID=t["id"],
                            seconds=sec,
                            x=x,
                            y=y,
                            speed=np.linalg.norm(t["v"]),
                            acceleration=np.linalg.norm(t["a"]),
                            support=t["support"],
                            lost_s=t["age"],
                            zone_ETA=p.r["eta"][t["id"]],
                        )
                    )
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        if p.r["hits"]:
            st.dataframe(pd.DataFrame(p.r["hits"]))
    st.subheader("Stopping distance")
    if p.unit != "m" or p.r["state"] != "CLEAR":
        st.info(
            "Metric advice disabled. Requires a verified ground plane and clear tracking."
        )
        return
    st.caption(
        f"Level road · d = v × {c['reaction']} + v² / (2 × {c['friction']} × 9.81). Illustrative only. Distance follows the forecast to zone entry."
    )
    results = []
    for t in other if simulate else p.tracks:
        eta = (r if simulate else p.r)["eta"][t["id"]]
        if eta is not None:
            points = t["path"][: round(eta / c["step"]) + 1]
            if np.all((points >= 0) & (points <= [p.road["width"], p.road["length"]])):
                d = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
                results.append(
                    dict(ID=t["id"], **advice(np.linalg.norm(t["v"]), d, p.unit, c))
                )
    if results:
        st.table(results)
    else:
        st.info("No zone entry within the calibrated area.")


def history(df: pd.DataFrame, c: dict, alerts: bool):
    if df.empty:
        st.info("No episodes logged yet.")
        return
    df = df.copy()
    df["group"] = df.source + " · " + df.camera + " · " + df.road
    group = st.selectbox("Source and road", df.group.unique())
    d = df[df.group == group]
    st.download_button("Download CSV", d.to_csv(index=False), "episodes.csv")
    if alerts:
        event = st.selectbox("Episode", d.event)
        row = d[d.event == event].iloc[0]
        st.subheader(row.level + " · " + row.state)
        st.caption(
            f"{row.timestamp} · source clock {row.seconds:.2f} s · support {row.support}"
        )
        st.write(row.reason, row.action)
        if row.evidence and Path(row.evidence).is_file():
            st.image(row.evidence)
        st.caption(f"ID, class, speed ({row.unit}/s), support · {row.movement}")
        st.caption(
            "Support reflects detection confidence, sample count and age. It is not a calibrated probability."
        )
    else:
        st.caption(
            "Observed prototype risk hotspots · UTC processing hours. Replays can duplicate events. Counts do not establish accident rates."
        )
        r = risks(d)
        if not r.empty:
            a, b = st.columns(2)
            a.plotly_chart(px.histogram(r, x="hour", color="level"))
            b.plotly_chart(px.histogram(r, x="timestamp", color="level"))
            st.plotly_chart(heatmap(r))
            ranked = rank(r, c)
            if ranked.empty:
                st.info("Insufficient nearby observations for a cluster.")
            else:
                st.dataframe(ranked)
        st.dataframe(d, hide_index=True)
