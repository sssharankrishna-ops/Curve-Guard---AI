"""CurveGuard local dashboard. Run with streamlit run app.py."""

import time
from pathlib import Path

import streamlit as st
import yaml

from dashboard.components.settings import settings
from dashboard.components.studio import studio
from dashboard.pages.analysis import analysis, history
from main import Pipeline
from src.database.event_repository import counts_for, events
from src.video.demo import ROAD
from src.video.feed import Feed

st.set_page_config(page_title="CurveGuard AI", page_icon="◈", layout="wide")
st.markdown(
    "<style>" + Path("dashboard/styles/theme.css").read_text() + "</style>",
    unsafe_allow_html=True,
)
s = st.session_state
pages = [
    "Command centre",
    "Live road monitoring",
    "Road geometry studio",
    "Predictive intelligence",
    "What-if simulator",
    "Near-miss intelligence",
    "Explainable alert centre",
    "System configuration",
]
if "cfg" not in s:
    s.detectors = {}
    s.cfg = yaml.safe_load(Path("config.yaml").read_text())
    s.sources = {"A": ("Demo", "Demo")}
    s.roads = {}
    s.feeds = {}
    s.pipes = {}
    s.status = {}
    s.running = False
    s.restart = False


def stop():
    for f in s.feeds.values():
        f.close()
    s.feeds = {}
    s.running = False


def start():
    stop()
    s.pipes = {}
    s.status = {}
    for cam, (kind, value) in s.sources.items():
        road = s.roads.get(cam) or (ROAD if kind == "Demo" else {})
        source = kind
        if kind != "Demo" and not road:
            source += f" · {Path(str(value)).stem[:10]}"
        p = Pipeline(s.cfg, road, source, cam)
        s.pipes[cam] = p
        try:
            detector = s.detectors.pop(cam, None)
            if detector and detector.c != s.cfg:
                detector = None
            s.feeds[cam] = Feed(value, s.cfg, detector)
            if kind != "Demo":
                s.detectors[cam] = s.feeds[cam].detector
            s.status[cam] = "Ready"
        except Exception as e:
            s.status[cam] = str(e)
            p.process(None, [], 0)
    s.running = bool(s.feeds)


def tick():
    for cam, f in list(s.feeds.items()):
        p = s.pipes[cam]
        then = time.perf_counter()
        try:
            p.process(*f.read())
            s.status[cam] = (
                f"Frame {f.i} · {1 / (time.perf_counter() - then):.1f} processing fps"
            )
        except Exception as e:
            if isinstance(e, EOFError):
                s.status[cam] = "Ended · last frame"
            else:
                s.status[cam] = str(e)
                p.process(None, [], 0)
            f.close()
            del s.feeds[cam]
    s.running = bool(s.feeds)


def panel(cam: str, p):
    st.caption(f"CAM {cam}   /   {p.meta['source'].upper()}   /   {s.status[cam]}")
    if p.image is not None:
        st.image(p.image, channels="BGR", width="stretch")
    st.markdown(f"**{p.r['level']}**   ·   {p.r['state']}   ·   {p.unit}")
    st.write(p.r["reason"])
    st.caption(p.r["action"])


def dashboard():
    if s.restart:
        stop()
        s.pipes = {}
        s.status = {}
        s.restart = False
    with st.sidebar:
        st.markdown("## ◈ CurveGuard :green[AI]")
        st.caption("ROAD INTELLIGENCE   /   2.1")
        page = st.radio("Workspace", pages, label_visibility="collapsed")
        st.divider()
        cam = st.selectbox("Focus camera", list(s.sources))
        st.caption("  •  ".join(f"{k} / {v[0]}" for k, v in s.sources.items()))
        st.caption("Research prototype · no driving decisions")
        bundle = Path("../CurveGuard-AI-2.1.zip")
        if bundle.exists():
            st.download_button("Download source ZIP", bundle.read_bytes(), bundle.name)
    st.markdown(
        '<div class="kicker">CURVEGUARD   /   '
        + ("SYNTHETIC SCENARIO" if s.sources[cam][0] == "Demo" else "LOCAL ANALYSIS")
        + "</div>",
        unsafe_allow_html=True,
    )
    st.title(page)
    idx = pages.index(page)
    if idx > 1:
        s.running = False
    if idx == 7:
        settings()
        return
    if idx in (5, 6):
        history(events(s.cfg["database"]), s.cfg, idx == 6)
        return
    if idx in (0, 1):
        if not s.pipes and s.sources == {"A": ("Demo", "Demo")} and not s.roads:
            start()
            for _ in range(21):
                tick()
            s.running = False

        a, b, d = st.columns(3)
        if a.button("Start / restart", type="primary", width="stretch"):
            start()
            st.rerun()
        if b.button(
            "Pause" if s.running else "Resume", disabled=not s.feeds, width="stretch"
        ):
            s.running = not s.running
            st.rerun()
        if d.button("Release inputs", width="stretch"):
            stop()
            st.rerun()

        @st.fragment(run_every=0.12 if s.running else None)
        def live():
            if s.running:
                tick()
                if not s.running:
                    st.rerun()
            if not s.pipes:
                st.info("Start monitoring to process the configured inputs.")
                return
            st.caption(
                "Processing" if s.running else "Snapshot · monitoring stopped or paused"
            )
            if idx == 1:
                for col, (k, p) in zip(st.columns(len(s.pipes)), s.pipes.items()):
                    with col:
                        panel(k, p)
                st.caption(
                    "Blue history · mint forecast · amber lost estimate / conflict area · violet blind region"
                )
            else:
                p = s.pipes[cam]
                counts = counts_for(s.cfg["database"], p.meta)
                for col, label, val in zip(
                    st.columns(4),
                    ["Tracks · run", "Frame risk", "Warnings · log", "Critical · log"],
                    [
                        p.history.total,
                        p.r["level"],
                        counts.get("WARNING", 0),
                        counts.get("CRITICAL", 0),
                    ],
                ):
                    col.metric(label, val)
                left, right = st.columns([2, 1])
                with left:
                    panel(cam, p)
                with right:
                    with st.container(border=True):
                        st.subheader("Arrival forecast")
                        for t in p.tracks:
                            eta = p.r["eta"][t["id"]]
                            st.write(
                                f"**#{t['id']}  {t['class'].title()}**   ·   "
                                + (f"{eta:.1f} s" if eta is not None else "No zone ETA")
                            )
                            st.progress(
                                float(min(1, t["support"])),
                                text=f"Track support  {t['support']:.0%}",
                            )
                        if not p.tracks:
                            st.caption("No tracked vehicles")
                    st.caption(
                        f"SQLite connected  ·  {p.c['device']}  ·  {p.c['motion']}  ·  {p.c['horizon']} s"
                    )

        live()
        return
    p = s.pipes.get(cam)
    if idx == 2:
        studio(p, cam)
    elif p:
        analysis(p, idx == 4)
    else:
        st.info("Start monitoring first.")


try:
    dashboard()
except Exception as exc:
    stop()
    st.error(f"Processing stopped · UNCERTAIN · {exc}")
