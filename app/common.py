"""Shared pieces of the dashboard."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from knitcheck.config import load_config  # noqa: E402
from knitcheck.inference.detectors import available_models, load_detector  # noqa: E402
from knitcheck.inspection.store import Store  # noqa: E402
from knitcheck.schema import LABELS  # noqa: E402

DEMO = "Demo mode (no trained model)"
PLOT = {"displaylogo": False, "modeBarButtonsToRemove": ["select2d", "lasso2d", "zoom2d", "pan2d", "autoScale2d"]}


@st.cache_data
def config() -> dict:
    return load_config()


@st.cache_resource
def store() -> Store:
    return Store()


@st.cache_resource(show_spinner="Loading the model")
def _load(kind: str, folder: str | None, modified: float):
    return load_detector(kind, Path(folder) if folder else None)


def choose_detector(key: str, disabled=False):
    """Model picker. Trained models first; demo mode is always there and is the default when nothing is trained."""
    models = available_models()
    title = st.selectbox("Detector", [*models, DEMO], key=key, disabled=disabled)
    kind, folder = models.get(title, ("demo", None))
    return title, kind, folder


def detector(kind: str, folder: Path | None):
    stamp = max(p.stat().st_mtime for p in folder.iterdir()) if folder else 0.0
    return _load(kind, str(folder) if folder else None, stamp)


def provenance(note: str, trained: bool) -> None:
    """The basis of any result is stated wherever results are shown."""
    if not trained:
        st.warning(note, icon=":material/science:")
    elif "SYNTHETIC" in note:
        st.warning(note + " Use it to judge the workflow, not the accuracy to expect in a mill.", icon=":material/science:")
    else:
        st.info(note, icon=":material/info:")


def defect_table(defects: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{"No.": d["number"], "Category": LABELS[d["category"]], "Position (m)": d["position_m"],
                          "Across (mm)": d["across_mm"], "Length (mm)": d["length_mm"], "Width (mm)": d["width_mm"],
                          "Confidence": d["confidence"], "Frames": d["frames_seen"]} for d in defects])


TABLE = {"Position (m)": st.column_config.NumberColumn(format="%.2f"), "Across (mm)": st.column_config.NumberColumn(format="%.0f"),
         "Length (mm)": st.column_config.NumberColumn(format="%.0f"), "Width (mm)": st.column_config.NumberColumn(format="%.0f"),
         "Confidence": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")}
