import json

import pandas as pd
import streamlit as st
from common import PLOT

from knitcheck.config import RESULTS
from knitcheck.evaluation import charts
from knitcheck.schema import CLASSES, LABELS, MODEL_LABELS

ROLES = {"test_seen": "Seen fabrics", "test_unseen_colour": "New colours", "test_unseen_texture": "New textures",
         "test_unseen_pattern": "New patterns", "test_unseen_colour_texture": "New colour and texture"}
pct = lambda v: "–" if v is None else f"{v:.1%}"  # noqa: E731
KINDS = ["yolo", "anomaly"]

st.subheader("Model performance")
sets = sorted((p.name for p in RESULTS.glob("*") if any(p.glob("*.json"))), key=lambda n: ("synthetic" in n, n))
if not sets:
    st.info("No measured results yet. Train both models, then run: python scripts/evaluate.py")
    st.stop()
name = st.selectbox("Result set", sets, format_func=lambda n: n.replace("_on_", " models tested on ")) if len(sets) > 1 else sets[0]
data = {p.stem: json.loads(p.read_text()) for p in (RESULTS / name).glob("*.json")}
meta = next(iter(data.values()))["meta"]
sources = {d["meta"]["evaluated_on"] for k, d in data.items() if k not in ("external", "rolls")}
if any("synthetic" in s for s in sources):
    st.warning("Measured results, but on SYNTHETIC rendered fabric. They show how the two approaches behave under controlled "
               "changes. They are not evidence of accuracy on real fabric.", icon=":material/science:")
else:
    st.info(f"Measured on real photographs: {', '.join(sorted(sources))}.", icon=":material/info:")
st.caption(f"Run {meta['created'][:10]} on {meta['hardware']}.")


def table(df: pd.DataFrame):
    with st.expander("Show the numbers"):
        st.dataframe(df, hide_index=True)


have = [k for k in ("comparison", "lighting", "adaptation", "speed", "rolls", "external") if k in data]
titles = {"comparison": "Accuracy and unseen fabrics", "lighting": "Lighting", "adaptation": "New production order",
          "speed": "Fabric speed", "rolls": "Whole rolls", "external": "Real photographs"}
for tab, key in zip(st.tabs([titles[k] for k in have]), have):
    d = data[key]
    with tab:
        if key == "comparison":
            m = d["models"]
            roles = list(m["yolo"]["test"])
            first = {k: m[k]["test"][roles[0]] for k in KINDS}
            st.markdown(f"**On {ROLES[roles[0]].lower()}**, {first['yolo']['images']} test images with {first['yolo']['defects']} defects")
            rows = {"Precision": "precision", "Recall": "recall", "Missed defect rate": "missed_defect_rate",
                    "False positive rate": "false_positive_rate", "Defective images flagged": "image_recall", "AUROC (image level)": "auroc", "mAP at IoU 0.5": "map50",
                    "mAP at IoU 0.5 to 0.95": "map50_95", "Correct category, of defects found": "category_accuracy"}
            st.dataframe(pd.DataFrame([{"Metric": t, **{MODEL_LABELS[k]: pct(first[k].get(f)) for k in KINDS}} for t, f in rows.items()]
                                      + [{"Metric": "Inference time per frame", **{MODEL_LABELS[k]: f"{m[k]['latency']['median_ms']:.0f} ms" for k in KINDS}}]),
                         hide_index=True)
            st.caption(f"A defect counts as found when a box overlaps it with IoU of at least {d['hit_iou']}. The false positive rate is the share "
                       "of defect-free images that raised an alarm. mAP and category do not apply to the anomaly model.")
            groups = [ROLES.get(r, r) for r in roles]
            get = lambda f: {k: [m[k]["test"][r].get(f) for r in roles] for k in KINDS}  # noqa: E731
            a, b = st.columns(2, gap="large")
            with a:
                st.markdown("**Defects found (recall) by fabric**")
                st.plotly_chart(charts.model_bars(groups, get("recall"), get("recall_ci")), config=PLOT, key="recall")
            with b:
                st.markdown("**False alarms on defect-free images by fabric**")
                st.plotly_chart(charts.model_bars(groups, get("false_positive_rate"), get("false_positive_rate_ci")), config=PLOT, key="fpr")
            st.caption("Whiskers are 95% intervals.")
            table(pd.DataFrame([{"Model": MODEL_LABELS[k], "Fabric": ROLES.get(r, r),
                                 **{t: pct(m[k]["test"][r].get(f)) for t, f in rows.items()}} for k in KINDS for r in roles]))
            st.markdown(f"**Recall by category**, {ROLES[roles[0]].lower()}")
            st.plotly_chart(charts.model_bars([LABELS[c] for c in CLASSES],
                                              {k: [first[k]["recall_by_category"][c] for c in CLASSES] for k in KINDS}), config=PLOT, key="cat")
        elif key == "lighting":
            conditions = list(d["models"]["yolo"])
            st.write("The same seen-fabric test images under simulated lighting changes.")
            for f, t in (("recall", "Defects found (recall)"), ("false_positive_rate", "False alarms on defect-free images")):
                st.markdown(f"**{t}**")
                st.plotly_chart(charts.model_bars([c.capitalize() for c in conditions],
                                                  {k: [d["models"][k][c][f] for c in conditions] for k in KINDS},
                                                  {k: [d["models"][k][c][f + "_ci"] for c in conditions] for k in KINDS}), config=PLOT, key=f"l-{f}")
        elif key == "adaptation":
            st.write("A unit switches to a fabric the models have never seen. PatchCore can relearn it from defect-free frames alone; "
                     "YOLO needs images of the new fabric with its defects labelled.")
            if d.get("note"):
                st.info(d["note"])
            for order, res in d["orders"].items():
                st.markdown(f"##### {order}")
                a, b = st.columns(2, gap="large")
                for col, f, t in ((a, "recall", "Defects found (recall)"), (b, "false_positive_rate", "False alarms on defect-free images")):
                    col.markdown(t)
                    col.plotly_chart(charts.model_lines({k: [r["shots"] for r in res[k]] for k in KINDS}, {k: [r[f] for r in res[k]] for k in KINDS},
                                                        "Images of the new fabric used", 270, hover_x="%{x} images"), config=PLOT, key=f"{order}-{f}")
                table(pd.DataFrame([{"Model": MODEL_LABELS[k], "Images used": r["shots"], "Adaptation time (s)": r["seconds"], "Precision": pct(r["precision"]),
                                     "Recall": pct(r["recall"]), "False positive rate": pct(r["false_positive_rate"])} for k in KINDS for r in res[k]]))
        elif key == "speed":
            s = d["assumptions"]
            cols = st.columns(2, gap="large")
            for col, k in zip(cols, KINDS):
                r = d["models"][k]
                col.metric(f"{MODEL_LABELS[k]}: maximum practical speed", f"{r['max_speed_m_min']:.0f} m/min")
                col.caption(f"Motion blur allows {r['blur_limit_m_min']:.0f} m/min, frame rate {r['frame_rate_limit_m_min']:.0f} m/min "
                            f"({r['latency']['median_ms']:.0f} ms per frame). The lower one applies.")
            st.markdown("**Defects found as the fabric speeds up**")
            st.plotly_chart(charts.model_lines({k: [c["speed_m_min"] for c in d["models"][k]["blur_curve"]] for k in KINDS},
                                               {k: [c["recall"] for c in d["models"][k]["blur_curve"]] for k in KINDS},
                                               "Fabric speed (m/min)", hover_x="%{x} m/min"), config=PLOT)
            st.caption(f"Assumes {s['field_of_view_mm']} mm of fabric in view, {1000 * s['exposure_s']:g} ms exposure and a {s['camera_fps']} fps camera, "
                       f"each defect seen in {s['min_hits']} frames, and at most {s['accepted_recall_loss']:.0%} of recall lost to blur. "
                       "Blur is simulated. A shorter exposure with stronger light raises the blur limit in proportion.")
        elif key == "rolls":
            st.write("The complete inspection on synthetic roll videos with known defects: detection, position tracking and counting each defect once.")
            st.dataframe(pd.DataFrame([{"Fabric": r["fabric"], "Speed (m/min)": f"{r['speed_m_min']}" + (", uneven" if r["speed_varies"] else ""),
                                        "Model": MODEL_LABELS[r["model"]], "Defects found": f"{r['found']} of {r['true_defects']}",
                                        "Extra records": r["extra_records"], "Median position error (mm)": r["median_position_error_mm"],
                                        "Measured length (m)": f"{r['measured_length_m']:.2f} of {r['true_length_m']:.2f}"} for r in d["rolls"]]), hide_index=True)
        else:
            st.write(f"{d['dataset']}. {d['note']}")
            st.dataframe(pd.DataFrame([{"Model": MODEL_LABELS[k], "Defects found": f"{round(v['recall'] * v['defects'])} of {v['defects']}",
                                        "Recall": pct(v["recall"]), "95% interval": " to ".join(pct(x) for x in v["recall_ci"]),
                                        "Boxes drawn": v["predictions"], "Precision": pct(v["precision"])} for k, v in d["models"].items()]), hide_index=True)
