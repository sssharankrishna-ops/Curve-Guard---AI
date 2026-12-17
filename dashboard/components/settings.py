import hashlib
import json
from pathlib import Path

import streamlit as st


def settings():
    s = st.session_state
    c = s.cfg.copy()
    sources = {}
    roads = {}
    st.caption(
        "Changes apply on the next start. Each input has its own detector and tracker."
    )
    for name in ["A", "B"]:
        with st.expander("Camera " + name, expanded=name == "A"):
            last = s.sources.get(name)
            options = (
                ["Demo", "Recording", "Webcam"]
                if name == "A"
                else ["Off", "Recording", "Webcam"]
            )
            kind = st.selectbox(
                "Input " + name, options, index=options.index(last[0]) if last else 0
            )
            if kind == "Off":
                continue
            if kind == "Recording":
                f = st.file_uploader(
                    "Upload " + name, type=["mp4", "avi", "mov", "mkv"]
                )
                if f:
                    path = Path("data/raw") / (
                        hashlib.sha256(f.getbuffer()).hexdigest() + Path(f.name).suffix
                    )
                    if not path.exists():
                        path.write_bytes(f.getbuffer())
                    value = str(path)
                elif last and last[0] == kind:
                    value = last[1]
                    st.caption("Using previous upload")
                else:
                    value = None
            elif kind == "Webcam":
                value = st.number_input(
                    "Local device " + name,
                    0,
                    20,
                    last[1] if last and last[0] == kind else int(name == "B"),
                )
            else:
                value = "Demo"
            sources[name] = (kind, value)
            opts = ["Default"] + sorted(
                p.stem for p in Path("data/configurations").glob("*.json")
            )
            selected = st.selectbox(
                "Road " + name,
                opts,
                index=opts.index(s.roads.get(name, {}).get("name", "Default")),
            )
            roads[name] = (
                json.loads(Path(f"data/configurations/{selected}.json").read_text())
                if selected != "Default"
                else {}
            )
    left, right = st.columns(2)
    with left:
        c["model"] = st.selectbox(
            "Local nano weights",
            sorted(set([c["model"], "yolo11n.pt", "yolov8n.pt"])),
            index=sorted(set([c["model"], "yolo11n.pt", "yolov8n.pt"])).index(
                c["model"]
            ),
        )
        c["confidence"] = st.slider(
            "Detection threshold", 0.05, 0.95, float(c["confidence"])
        )
        c["resolution"] = st.number_input(
            "Inference size", 224, 1280, c["resolution"], 32
        )
        c["device"] = st.radio(
            "Device",
            ["cpu", "0"],
            index=int(c["device"] == "0"),
            horizontal=True,
            help="0 requires CUDA",
        )
        c["database"] = st.text_input("Local database filename", c["database"])
    with right:
        models = ["Linear", "Kalman", "Acceleration"]
        c["motion"] = st.selectbox("Forecast", models, index=models.index(c["motion"]))
        c["horizon"] = st.slider("Horizon (seconds)", 5, 10, c["horizon"])
        for k in [
            "critical",
            "warning",
            "radius_px",
            "radius_m",
            "reaction",
            "friction",
        ]:
            c[k] = st.number_input(
                k.replace("_", " ").title(), 0.01, 1000.0, float(c[k])
            )
    if st.button("Apply settings", type="primary"):
        if any(v is None for k, v in sources.values()) or len(
            set(sources.values())
        ) != len(sources):
            st.error("Supply distinct inputs.")
            return
        if (
            c["critical"] > c["warning"]
            or Path(c["database"]).name != c["database"]
            or not c["database"].endswith(".db")
        ):
            st.error("Check thresholds and use a local .db filename.")
            return
        s.cfg = c
        s.sources = sources
        s.roads = roads
        s.restart = True
        st.rerun()
