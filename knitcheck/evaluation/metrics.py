"""Metrics that treat both models alike.

Definitions (used in the UI, README and reports):
  defect hit          a labelled defect overlapped by a prediction with IoU >= hit_iou (default 0.1),
                      ignoring the category, because the anomaly model has none and draws coarse boxes
  recall              hits / labelled defects;  missed defect rate = 1 - recall
  precision           predictions that hit a labelled defect / all predictions
  false positive rate defect-free images with at least one prediction / defect-free images
  mAP                 YOLO only, computed by Ultralytics with categories and the usual IoU thresholds
"""
from __future__ import annotations

import math
import time

import numpy as np

from knitcheck.data import manifest
from knitcheck.data.preprocess import read_image
from knitcheck.schema import ANOMALY, CLASSES


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    lt, rb = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


def wilson(k: int, n: int) -> list[float] | None:
    """95% interval of a proportion."""
    if n == 0:
        return None
    z, p = 1.96, k / n
    d, c = 1 + z * z / n, p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(max(0, (c - m) / d), 4), round(min(1, (c + m) / d), 4)]


def predict(detect, df, transform=None) -> list[dict]:
    """Runs a detector over the images; keeps truth and predictions together."""
    out = []
    for image in df["image"]:
        img = read_image(image)
        h, w = img.shape[:2]
        found = detect(transform(img) if transform else img)
        out.append({"truth": manifest.read_labels(image, w, h),
                    "found": [(d.category, d.confidence, *d.box) for d in found]})
    return out


def score(records: list[dict], threshold: float, hit_iou: float = 0.1) -> dict:
    tp = n_pred = n_truth = hits = clean = clean_flagged = bad = bad_flagged = right = named = 0
    per = {c: [0, 0] for c in CLASSES}
    for r in records:
        found = [f for f in r["found"] if f[1] >= threshold]
        t = np.array([g[1:] for g in r["truth"]]).reshape(-1, 4)
        p = np.array([f[2:] for f in found]).reshape(-1, 4)
        m = iou_matrix(t, p)
        ok = m >= hit_iou
        for i, g in enumerate(r["truth"]):
            per[CLASSES[g[0]]][1] += 1
            if ok[i].any():
                hits += 1
                per[CLASSES[g[0]]][0] += 1
                name = found[int(m[i].argmax())][0]
                if name != ANOMALY:
                    named += 1
                    right += name == CLASSES[g[0]]
        n_truth += len(t)
        n_pred += len(p)
        tp += int(ok.any(0).sum()) if len(p) and len(t) else 0
        if len(t):
            bad += 1
            bad_flagged += len(p) > 0
        else:
            clean += 1
            clean_flagged += len(p) > 0
    div = lambda a, b: round(a / b, 4) if b else None  # noqa: E731
    recall, precision = div(hits, n_truth), div(tp, n_pred)
    return {
        "images": len(records), "defects": n_truth, "predictions": n_pred,
        "precision": precision, "precision_ci": wilson(tp, n_pred),
        "recall": recall, "recall_ci": wilson(hits, n_truth),
        "f1": round(2 * precision * recall / (precision + recall), 4) if precision and recall else 0.0,
        "missed_defect_rate": None if recall is None else round(1 - recall, 4),
        "false_positive_rate": div(clean_flagged, clean), "false_positive_rate_ci": wilson(clean_flagged, clean),
        "image_recall": div(bad_flagged, bad), "category_accuracy": div(right, named),
        "recall_by_category": {c: div(*v) for c, v in per.items()},
    }


def best_threshold(records, hit_iou) -> tuple[float, float]:
    """Confidence with the highest F1; the middle of the range when several tie. Validation split only."""
    grid = np.arange(0.05, 0.95, 0.05)
    f1 = [score(records, t, hit_iou)["f1"] for t in grid]
    best = grid[np.isclose(f1, max(f1))]
    return round(float(best[len(best) // 2]), 2), max(f1)


def auroc(clean: list[float], bad: list[float]) -> float | None:
    if not clean or not bad:
        return None
    from sklearn.metrics import roc_auc_score

    return round(float(roc_auc_score([0] * len(clean) + [1] * len(bad), clean + bad)), 4)


def latency(detect, frames, repeats: int = 60) -> dict:
    """Per-frame time including pre- and post-processing."""
    for f in frames[:5]:
        detect(f)
    ms = []
    for i in range(repeats):
        t = time.perf_counter()
        detect(frames[i % len(frames)])
        ms.append(1000 * (time.perf_counter() - t))
    return {"median_ms": round(float(np.median(ms)), 1), "p95_ms": round(float(np.percentile(ms, 95)), 1),
            "frames_per_second": round(1000 / float(np.median(ms)), 1), "frame_size": list(frames[0].shape[1::-1])}
