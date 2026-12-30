"""Quality summary, using the four-point system (the basis of ASTM D5430)."""
from __future__ import annotations

import math
from collections import Counter, defaultdict

from knitcheck.schema import ANOMALY, CLASSES, LABELS

INCH, YARD = 25.4, 914.4


def points(category: str, size_mm: float) -> int:
    """Penalty for one defect of the given longest dimension."""
    inches = size_mm / INCH
    if category == "hole":
        return 2 if inches <= 1 else 4
    return 1 if inches <= 3 else 2 if inches <= 6 else 3 if inches <= 9 else 4


def summarise(defects: list[dict], length_m: float, width_mm: float, min_length_m: float = 5,
              accept_points: float = 40) -> dict:
    per_yard = defaultdict(int)
    for d in defects:
        per_yard[int(d["position_m"] * 1000 // YARD)] += points(d["category"], max(d["length_mm"], d["width_mm"]))
    total = sum(min(4, p) for p in per_yard.values())  # at most 4 points per linear yard
    area = length_m * 1000 / YARD * width_mm / YARD
    rate = total / area * 100 if area > 0 else math.nan
    counts = Counter(d["category"] for d in defects)
    long_enough = length_m >= min_length_m
    grade = "Not graded" if not long_enough else "Accept" if rate <= accept_points else "Reject"
    n = len(defects)
    main = max(counts, key=counts.get) if counts else None
    text = [f"{n} defect{'s' * (n != 1)} in {length_m:.2f} m of fabric."]
    if main:
        text.append(f"Most frequent: {LABELS[main].lower()} ({counts[main]}).")
    text.append(f"{rate:.0f} points per 100 sq yd against a limit of {accept_points:g}." if long_enough
                else f"Pieces under {min_length_m:g} m are not graded.")
    return {"grade": grade, "total_defects": n, "points": total, "points_per_100_sqyd": round(rate, 1) if area > 0 else None,
            "defects_per_metre": round(n / length_m, 3) if length_m > 0 else None,
            "by_category": {c: counts.get(c, 0) for c in [*CLASSES, ANOMALY] if c != ANOMALY or counts.get(ANOMALY)},
            "text": " ".join(text)}
