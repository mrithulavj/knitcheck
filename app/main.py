"""streamlit run app/main.py"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

st.set_page_config(page_title="KnitCheck", page_icon=":material/grid_on:", layout="wide")
st.html("<style>.block-container{padding-top:3.2rem;max-width:1320px} [data-testid='stMetricValue']{font-size:1.7rem}</style>")
st.navigation([
    st.Page("views/inspect_roll.py", title="Inspect a roll", icon=":material/videocam:", default=True),
    st.Page("views/records.py", title="Roll records", icon=":material/list_alt:"),
    st.Page("views/photo.py", title="Check a photo", icon=":material/image:"),
    st.Page("views/performance.py", title="Model performance", icon=":material/monitoring:"),
], position="top").run()
