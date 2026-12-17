import json
import re
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

from src.geometry.calibration import matrix
from src.geometry.conflict_zone import inside
from src.geometry.perspective import bird
from src.geometry.road_mapper import draw


def studio(p, cam: str):
    """Capture a frame or image and persist road coordinates at source resolution."""
    s = st.session_state
    folder = Path("data/configurations")
    img = st.file_uploader(
        "Road reference · or pause on a monitoring frame", type=["jpg", "png", "jpeg"]
    )
    frame = (
        cv2.imdecode(np.frombuffer(img.getvalue(), np.uint8), 1)
        if img
        else getattr(p, "raw", None)
    )
    if frame is None:
        st.info("Upload an image or run a source first.")
        return
    h, w = frame.shape[:2]
    name = st.text_input("Road ID", "approach" + cam)
    if not re.fullmatch("[a-zA-Z0-9_-]{1,60}", name):
        st.warning("Use letters, numbers, _ or -")
        return
    path = folder / (name + ".json")
    key = f"draft{cam}{name}{h}x{w}"
    if key not in s:
        s[key] = (
            json.loads(path.read_text())
            if path.exists()
            else dict(name=name, shape=[h, w])
        )
    road = s[key]
    if road["shape"] != [h, w]:
        st.error("Choose a new ID for this resolution.")
        return
    layer = st.radio(
        "Click successive vertices. Trace curves with short segments.",
        ["edge", "lane", "blind", "zone", "corners"],
        horizontal=True,
    )
    points = road.setdefault(layer, [])
    left, right = st.columns([3, 1])
    with right:
        st.metric("Vertices", len(points))
        if st.button("Undo point") and points:
            points.pop()
        if st.button("Clear layer"):
            points.clear()
        st.caption(
            "Corners in clockwise order from top left. Use a measured rectangle on level ground."
        )
    with left:
        hit = streamlit_image_coordinates(
            cv2.cvtColor(draw(frame, road), cv2.COLOR_BGR2RGB),
            key=key + layer,
            use_column_width="always",
            cursor="crosshair",
        )
        if (
            hit
            and hit != s.get("previous_click")
            and hit.get("unix_time", 0) > s.get("clicktime", -1)
        ):
            s.previous_click = hit
            s.clicktime = hit.get("unix_time", 0)
            points.append(
                [
                    round(hit["x"] * w / hit["width"]),
                    round(hit["y"] * h / hit["height"]),
                ]
            )
            st.rerun()
    road["metric"] = st.checkbox(
        "I verified the four ground points and measured dimensions",
        road.get("metric", False),
        key=key + "verify",
    )
    if road["metric"]:
        road["width"] = st.number_input(
            "Ground width (m)", 0.1, 1000.0, road.get("width", 10.0), key=key + "width"
        )
        road["length"] = st.number_input(
            "Ground length (m)",
            0.1,
            1000.0,
            road.get("length", 20.0),
            key=key + "length",
        )
        try:
            H = matrix(road.get("corners", []), road["width"], road["length"])
            if any(not inside(road["corners"], q) for q in road.get("zone", [])):
                raise ValueError("Place the zone within the rectangle")
            st.image(
                bird(draw(frame, road), H, road["width"], road["length"]),
                channels="BGR",
                caption="Ground plane",
            )
        except ValueError as e:
            st.warning(str(e))
            return
    if st.button("Save road", type="primary"):
        if any(0 < len(road.get(k, [])) < 3 for k in ("zone", "blind")):
            st.warning("Regions need at least three vertices.")
            return
        path.write_text(json.dumps(road))
        st.success(
            "Saved. Select this road in System configuration and start a new session."
        )
