import cv2
import numpy as np
import streamlit as st
from common import choose_detector, detector, provenance

from knitcheck.inference.detectors import draw, heat_overlay
from knitcheck.schema import LABELS

st.subheader("Check a photo")
left, right = st.columns([1, 2.7], gap="large")
with left:
    title, kind, folder = choose_detector("photo-detector")
    up = st.file_uploader("Fabric photo", type=["jpg", "jpeg", "png", "bmp", "webp"])
with right:
    d = detector(kind, folder)
    provenance(d.note, d.trained)
    if up:
        img = cv2.imdecode(np.frombuffer(up.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            st.error("This file could not be read as an image.")
            st.stop()
        found = d.detect(img)
        base = heat_overlay(img, d.last_map, d.model.threshold) if kind == "anomaly" else img
        st.image(cv2.cvtColor(draw(base, found), cv2.COLOR_BGR2RGB))
        if found:
            st.dataframe([{"Category": LABELS[f.category], "Confidence": round(f.confidence, 2),
                           "Box (px)": ", ".join(f"{v:.0f}" for v in f.box)} for f in found], hide_index=True)
        else:
            st.write("No defect detected.")
    else:
        st.write("Upload a photo to see what the selected detector finds. Photos are not saved.")
