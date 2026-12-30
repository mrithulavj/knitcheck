"""One row per defect, with the roll's identity repeated so that files can be concatenated."""
from __future__ import annotations

import csv
import io

COLUMNS = ["roll_id", "reference", "fabric", "inspected", "detector", "trained_model", "provenance", "length_m",
           "total_defects", "grade", "defect_number", "category", "position_m", "across_mm", "length_mm", "width_mm",
           "confidence", "frames_seen"]


def _safe(v):
    """Operator-typed text must not run as a spreadsheet formula."""
    return "'" + v if isinstance(v, str) and v[:1] in "=+-@\t\r" and v else v


def build(roll: dict, defects: list[dict]) -> bytes:
    base = {"roll_id": roll["roll_id"], "reference": roll["reference"], "fabric": roll["fabric"],
            "inspected": roll["started"], "detector": roll["detector"], "trained_model": "yes" if roll["trained"] else "no",
            "provenance": roll["provenance"], "length_m": roll["length_m"],
            "total_defects": roll["summary"]["total_defects"], "grade": roll["summary"]["grade"]}
    buf = io.StringIO()
    w = csv.DictWriter(buf, COLUMNS, extrasaction="ignore")
    w.writeheader()
    for d in defects or [{}]:  # a roll without defects still gets a row
        w.writerow({k: _safe(v) for k, v in {**base, **d, "defect_number": d.get("number", "")}.items()})
    return buf.getvalue().encode("utf-8-sig")
