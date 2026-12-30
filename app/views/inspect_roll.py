import tempfile
from pathlib import Path

import cv2
import streamlit as st
from common import DEMO, PLOT, TABLE, choose_detector, config, defect_table, detector, provenance, store

from knitcheck.data.synthetic import Fabric
from knitcheck.evaluation import charts
from knitcheck.evaluation.experiments import make_roll_video
from knitcheck.inspection.motion import DIRECTIONS
from knitcheck.inspection.session import InspectionSession
from knitcheck.inspection.sources import FileSource, LiveSource
from knitcheck.inspection.store import VAR
from knitcheck.schema import CLASSES

SAMPLE, UPLOAD, WEBCAM, PHONE = "Sample video (synthetic fabric)", "Upload a video", "Laptop webcam", "Phone camera"
cfg = config()
session: InspectionSession | None = st.session_state.get("session")
busy = bool(session and session.active)


def sample_video() -> str:
    path = VAR / "samples" / "synthetic_roll.mp4"
    if not path.exists():
        make_roll_video(path, 42, Fabric("navy", "jersey", "solid", 6.5), 12, cfg, n_defects=8, length_px=3800, wobble=0.3)
    return str(path)


def settings():
    """Returns a function that opens the chosen source, plus the inspection options."""
    kind = st.selectbox("Fabric source", [SAMPLE, UPLOAD, WEBCAM, PHONE], disabled=busy)
    stride, open_source, name = 1, None, kind
    if kind == UPLOAD:
        up = st.file_uploader("Fabric video", type=["mp4", "mov", "avi", "mkv", "webm"], disabled=busy)
        if up:
            name = up.name

            def open_source():
                folder = Path(st.session_state.setdefault("uploads", tempfile.mkdtemp(prefix="knitcheck_")))
                path = folder / ("video" + Path(up.name).suffix.lower())
                path.write_bytes(up.getbuffer())
                return FileSource(str(path), stride)
    elif kind == WEBCAM:
        index = st.number_input("Camera number", 0, 9, 0, disabled=busy, help="0 is usually the built-in camera, 1 a USB camera.")
        name, open_source = f"webcam {index}", lambda: LiveSource(int(index))
    elif kind == PHONE:
        url = st.text_input("Camera address", placeholder="http://192.168.1.20:8080/video", disabled=busy,
                            help="Install an IP camera app on the phone, join the same Wi-Fi as this computer, "
                                 "and enter the video address that the app shows.")
        if url.strip().lower().startswith(("http://", "https://", "rtsp://")):
            name, open_source = "phone camera", lambda: LiveSource(url.strip())
        elif url.strip():
            st.error("The address must start with http://, https:// or rtsp://.")
    else:
        def open_source():
            with st.spinner("Rendering the sample video"):
                return FileSource(sample_video(), stride)

    title, mkind, folder = choose_detector("detector", busy)
    a, b = st.columns(2)
    reference = a.text_input("Roll reference", placeholder="Lot or order no.", disabled=busy, max_chars=60)
    fabric = b.text_input("Fabric", placeholder="Navy single jersey", disabled=busy, max_chars=60)
    with st.expander("Position and camera"):
        by = st.radio("Fabric speed", ["Measure from the video", "Enter machine speed"], disabled=busy)
        speed = st.number_input("Speed (m/min)", 0.5, 200.0, 15.0, 0.5, disabled=busy) if by.startswith("Enter") else None
        fov = st.number_input("Fabric length in view (mm)", 20, 3000, cfg["inspection"]["field_of_view_mm"], 10, disabled=busy,
                              help="Lay a ruler under the camera, along the direction of travel. All positions and sizes depend on this.")
        direction = st.selectbox("Fabric moves", DIRECTIONS, disabled=busy, format_func=lambda d: f"{d} in the picture")
        if kind in (SAMPLE, UPLOAD):
            stride = st.number_input("Analyse every Nth frame", 1, 30, 2, disabled=busy)
    calibrate, heat = 0, False
    if mkind == "anomaly":
        heat = st.checkbox("Show anomaly heatmap", True, disabled=busy)
        if st.checkbox("Learn this fabric first", disabled=busy,
                       help="For a new order: the first frames are used as the reference for good fabric and are not inspected. "
                            "They must be free of defects."):
            calibrate = st.number_input("Defect-free frames to learn from", 4, 100, 20, disabled=busy)
    return open_source, (mkind, folder), dict(reference=reference.strip(), fabric=fabric.strip(), source_name=name,
                                              speed_m_min=speed, field_of_view_mm=fov, direction=direction,
                                              calibration_frames=calibrate, show_heatmap=heat)


@st.fragment(run_every=0.3 if busy else None)
def live():
    s = st.session_state["session"]
    snap = s.snapshot()
    if busy and not s.active:
        st.rerun()  # finished: redraw the page with the controls enabled
    video, side = st.columns([1.35, 1], gap="large")
    with video:
        if snap["view"] is not None:
            ok, jpg = cv2.imencode(".jpg", snap["view"], [cv2.IMWRITE_JPEG_QUALITY, 85])
            st.image(jpg.tobytes(), width="stretch")
        else:
            st.info("Waiting for the first frame")
        if snap["progress"] is not None and s.active:
            st.progress(snap["progress"])
    with side:
        st.caption(f"Roll {s.roll_id}" + ("  ·  learning this fabric" if snap["status"] == "calibrating" else ""))
        a, b = st.columns(2)
        a.metric("Defects found", len(snap["defects"]))
        b.metric("Length inspected", f"{snap['length_m']:.2f} m")
        a.metric("Detection time", f"{snap['latency_ms']:.0f} ms" if snap["latency_ms"] else "–")
        b.metric("Frames per second", f"{snap['fps']:.1f}" if snap["fps"] else "–")
        st.markdown("**Defects by category**")
        counts = snap["summary"]["by_category"] if snap["summary"] else {c: 0 for c in CLASSES}
        st.plotly_chart(charts.category_bars(counts), config={"displayModeBar": False}, key="live-categories")
    if snap["error"]:
        st.error(f"The inspection stopped: {snap['error']}" + (" The part already inspected was saved." if snap["frames"] else ""))
    elif snap["status"] == "finished" and s.result:
        st.success(f"{snap['summary']['grade']}. {snap['summary']['text']} The report is under Roll records.", icon=":material/check:")
    st.markdown("**Detection history**")
    if snap["defects"]:
        st.dataframe(defect_table(snap["defects"][::-1]), hide_index=True, column_config=TABLE, height=260, key="live-history")
    else:
        st.caption("No defect confirmed yet. A defect is listed once it has been seen in "
                   f"{s.cfg['min_hits']} frames.")


left, right = st.columns([1, 2.7], gap="large")
with left:
    st.subheader("Inspect a roll")
    open_source, (mkind, folder), options = settings()
    if busy:
        if st.button("Stop and save", type="primary", width="stretch"):
            session.stop()
            session.thread.join(timeout=20)
            st.rerun()
    elif st.button("Start inspection", type="primary", width="stretch", disabled=open_source is None):
        try:
            source = open_source()
        except RuntimeError as e:
            st.error(str(e))
        else:
            st.session_state["session"] = InspectionSession(source, detector(mkind, folder), cfg, store(), **options).start()
            st.rerun()
with right:
    if session:
        provenance(session.detector.note, session.detector.trained)
        live()
    else:
        d = detector(mkind, folder) if mkind != "demo" else None
        provenance(d.note if d else "No trained model is selected. " + DEMO + ".", bool(d))
        st.markdown("##### Choose a source and start")
        st.write("The camera should look straight down at the fabric, with even light and the whole width of the picture covered. "
                 "Each inspection gets its own roll ID, and its report can be downloaded afterwards.")
