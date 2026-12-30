import pandas as pd
import streamlit as st
from common import PLOT, TABLE, defect_table, provenance, store

from knitcheck.evaluation import charts
from knitcheck.reports import csv_report, pdf_report

st.subheader("Roll records")
rolls = store().rolls()
if not rolls:
    st.info("No roll has been inspected yet. Start one under Inspect a roll.")
    st.stop()

table = pd.DataFrame([{"Roll ID": r["roll_id"], "Reference": r["reference"], "Fabric": r["fabric"],
                       "Inspected": r["started"].replace("T", " "), "Length (m)": r["length_m"],
                       "Defects": r["summary"]["total_defects"], "Result": r["summary"]["grade"],
                       "Detector": r["detector"]} for r in rolls])
pick = st.dataframe(table, hide_index=True, on_select="rerun", selection_mode="single-row", key="rolls",
                    height=min(320, 38 + 35 * len(table)), column_config={"Length (m)": st.column_config.NumberColumn(format="%.2f")})
row = pick.selection.rows[0] if pick.selection.rows and pick.selection.rows[0] < len(rolls) else 0
roll, defects = store().roll(rolls[row]["roll_id"])
summary = roll["summary"]

st.divider()
head, csv_col, pdf_col = st.columns([3, 1, 1], vertical_alignment="bottom")
head.markdown(f"#### Roll {roll['roll_id']}")
csv_col.download_button("Download CSV", csv_report.build(roll, defects), f"{roll['roll_id']}.csv", "text/csv", width="stretch")
pdf_col.download_button("Download PDF", pdf_report.build(roll, defects), f"{roll['roll_id']}.pdf", "application/pdf",
                        type="primary", width="stretch")
provenance(roll["provenance"], bool(roll["trained"]))
if roll["status"] != "complete":
    st.error("This inspection stopped early, so the end of the roll was not checked.")

a, b, c, d = st.columns(4)
a.metric("Result", summary["grade"])
b.metric("Defects", summary["total_defects"])
c.metric("Length inspected", f"{roll['length_m']:.2f} m")
d.metric("Defects per metre", summary["defects_per_metre"])
st.write(summary["text"])
st.caption(f"Position {roll['position_method']}. Four-point grading on the {roll['width_mm']:.0f} mm in view; indicative only.")

if defects:
    st.plotly_chart(charts.roll_map(defects, roll["length_m"], roll["width_mm"]), config=PLOT)
    left, right = st.columns([2, 1], gap="large")
    left.dataframe(defect_table(defects), hide_index=True, column_config=TABLE)
    with right:
        st.markdown("**Defects by category**")
        st.plotly_chart(charts.category_bars(summary["by_category"]), config={"displayModeBar": False})
    shown = [x for x in defects if x["crop"]]
    if shown:
        st.markdown("**Defect images**")
        cols = st.columns(6)
        for i, x in enumerate(shown[:24]):
            cols[i % 6].image(x["crop"], caption=f"No. {x['number']}, {x['position_m']:.2f} m")
        if len(shown) > 24:
            st.caption(f"First 24 of {len(shown)} images.")
