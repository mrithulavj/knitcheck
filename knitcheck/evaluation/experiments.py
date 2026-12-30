"""The experiments. Each returns a plain dict that is written to results/<name>/<experiment>.json."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from knitcheck.config import MODELS, RESULTS, ROOT
from knitcheck.data import manifest
from knitcheck.data import synthetic as syn
from knitcheck.data.augment import LIGHTING, motion_blur
from knitcheck.data.preprocess import read_image
from knitcheck.evaluation.metrics import auroc, best_threshold, latency, predict, score
from knitcheck.inference.detectors import AnomalyDetector, YoloDetector
from knitcheck.models.card import hardware

LOW = 0.02  # confidence at which YOLO predictions are collected before thresholds are applied


def write(name: str, experiment: str, data_source: str, body: dict) -> Path:
    path = RESULTS / name / f"{experiment}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"experiment": experiment, "models": name, "evaluated_on": data_source, "hardware": hardware(),
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    path.write_text(json.dumps({"meta": meta, **body}, indent=2))
    return path


def load_pair(name: str) -> dict:
    return {"yolo": YoloDetector(MODELS / name / "yolo"), "anomaly": AnomalyDetector(MODELS / name / "anomaly")}


def low(d):
    """Detection function that keeps weak YOLO boxes, so that any threshold can be applied later."""
    return (lambda im: d.detect(im, LOW)) if d.kind == "yolo" else d.detect


def _source(df) -> str:
    return "+".join(sorted(df["source"].unique()))


# 1 --- detection accuracy, unseen fabrics, speed ------------------------------------------------
def comparison(name: str, df: pd.DataFrame, cfg: dict, data_name: str | None = None) -> dict:
    iou, pair = cfg["evaluation"]["hit_iou"], load_pair(name)
    thr, f1, chosen_on = pair["yolo"].threshold, None, "the model's own validation split"
    if name == data_name:  # never re-tune a model on a dataset it is only being tested on
        thr, f1 = best_threshold(predict(low(pair["yolo"]), df[df["role"] == "val"]), iou)
        pair["yolo"].set_threshold(thr)
    roles = manifest.test_roles(df)
    out = {"hit_iou": iou, "yolo_threshold": {"value": thr, "chosen_on": chosen_on, "val_f1": f1}, "models": {}}
    frames = [read_image(p) for p in df.loc[df["role"] == roles[0], "image"].head(20)]
    for kind, d in pair.items():
        res = {"card": d.card, "latency": latency(d.detect, frames), "test": {}}
        for role in roles:
            part = df[df["role"] == role]
            records = predict(low(d), part)
            s = score(records, d.threshold, iou)
            if kind == "yolo":
                peak = [max((f[1] for f in r["found"]), default=0.0) for r in records]
                s.update(_map(d, part, cfg, name, role))
            else:
                peak = [d.model.score(read_image(p)) for p in part["image"]]
            clean = [not r["truth"] for r in records]
            s["auroc"] = auroc([p for p, c in zip(peak, clean) if c], [p for p, c in zip(peak, clean) if not c])
            res["test"][role] = s
        out["models"][kind] = res
    return out


def _map(d: YoloDetector, part, cfg, name, role) -> dict:
    """mAP by Ultralytics on one test role."""
    work = ROOT / "runs" / name / "map" / role
    data = manifest.write_yolo_yaml(part.assign(role="val"), work, val_role="val", train_role="val")
    m = d.model.val(data=str(data), imgsz=d.imgsz, plots=False, verbose=False, workers=2,
                    project=str(work), name="val", exist_ok=True).box
    return {"map50": round(float(m.map50), 4), "map50_95": round(float(m.map), 4),
            "ap50_by_category": {d.model.names[int(c)]: round(float(a), 4) for c, a in zip(m.ap_class_index, m.ap50)}}


# 2 --- lighting ----------------------------------------------------------------------------------
def lighting(name: str, df: pd.DataFrame, cfg: dict) -> dict:
    """The same seen-fabric test images under each simulated lighting condition."""
    iou, part = cfg["evaluation"]["hit_iou"], df[df["role"] == "test_seen"]
    out = {"note": "Lighting is simulated on the test images; it was not photographed.", "models": {}}
    for kind, d in load_pair(name).items():
        out["models"][kind] = {c: score(predict(d.detect, part, fn), d.threshold, iou) for c, fn in LIGHTING.items()}
    return out


# 3 --- change of production order ----------------------------------------------------------------
ORDERS = {
    "Teal pique, solid": ("teal", "pique", "solid"),
    "Mustard jersey, striped": ("mustard", "jersey", "stripe"),
    "Pink terry, melange": ("pink", "terry", "melange"),
}


def synthetic_orders(cfg: dict, n_support=40, n_test=100) -> dict:
    """order -> (images available for adaptation, untouched test images)"""
    root = Path(cfg["data"]["root"]) / "synthetic_orders"
    out = {}
    for k, (title, (colour, structure, pattern)) in enumerate(ORDERS.items()):
        rows = []
        for i in range(2 * n_support + n_test):
            rng = np.random.default_rng([cfg["seed"], 77, k, i])
            role = "clean" if i < n_support else "labelled" if i < 2 * n_support else "test"
            clean = role == "clean" or (role == "test" and i % 3 == 0)
            f = syn.Fabric(colour, structure, pattern, 6.5, "white")
            img, boxes = syn.make_sample(rng, f, cfg["data"]["image_size"], clean)
            path = root / f"order{k}" / "images" / f"{i:04d}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            manifest.write_labels(path, boxes, *img.shape[1::-1])
            rows.append({"image": str(path), "source": "synthetic", "role": role, "group": str(i), "colour": colour,
                         "structure": structure, "pattern": pattern, "n_defects": len(boxes)})
        d = pd.DataFrame(rows)
        out[title] = (d[d["role"] != "test"], d[d["role"] == "test"])
    return out


def real_orders(df: pd.DataFrame, seed: int) -> dict:
    """Uses each held-out colour/texture as a stand-in for a new order. Groups never straddle the two parts."""
    out, unseen = {}, df[df["role"].str.startswith("test_unseen")]
    for (colour, structure), part in unseen.groupby(["colour", "structure"]):
        groups = part["group"].drop_duplicates().sample(frac=1, random_state=seed)
        half = set(groups[: len(groups) // 2])
        support, test = part[part["group"].isin(half)].copy(), part[~part["group"].isin(half)]
        support["role"] = np.where(support["n_defects"] > 0, "labelled", "clean")
        if (support["role"] == "clean").sum() >= 5 and (test["n_defects"] > 0).sum() >= 10 and (test["n_defects"] == 0).any():
            out[f"{colour} / {structure}"] = (support, test)
    return out


def adaptation(name: str, df: pd.DataFrame, cfg: dict) -> dict:
    """What does it cost to follow a new order: N clean frames for PatchCore, N labelled images for YOLO."""
    from knitcheck.training import yolo as trainer

    iou, pair = cfg["evaluation"]["hit_iou"], load_pair(name)
    orders = synthetic_orders(cfg) if _source(df) == "synthetic" else real_orders(df, cfg["seed"])
    replay = df[df["role"] == "train"].sample(min(120, int((df["role"] == "train").sum())), random_state=cfg["seed"])
    val = df[df["role"] == "val"]
    out = {"orders": {}}
    for title, (support, test) in orders.items():
        res = {"yolo": [], "anomaly": []}
        for kind, d in pair.items():
            res[kind].append({"shots": 0, "seconds": 0, **score(predict(d.detect, test), d.threshold, iou)})
        clean, labelled = support[support["role"] == "clean"], support[support["role"] == "labelled"]
        for n in cfg["evaluation"]["adaptation_shots"]:
            if len(clean) >= n:
                images = [read_image(p) for p in clean["image"].head(n)]
                t = time.time()
                d = pair["anomaly"].calibrated(images)
                sec = round(time.time() - t, 1)
                res["anomaly"].append({"shots": n, "seconds": sec, **score(predict(d.detect, test), d.threshold, iou)})
            if len(labelled) >= n:
                mix = pd.concat([labelled.head(n).assign(role="train"), replay, val], ignore_index=True)
                folder, t = ROOT / "runs" / name / "adapted", time.time()
                trainer.train(mix, cfg, f"{name}/finetune", weights=MODELS / name / "yolo" / "weights.pt", out=folder,
                              epochs=cfg["evaluation"]["yolo_finetune_epochs"], lr0=0.001, optimizer="AdamW", val=False)
                sec = round(time.time() - t, 1)
                d = YoloDetector(folder)
                res["yolo"].append({"shots": n, "seconds": sec,
                                    **score(predict(low(d), test), pair["yolo"].threshold, iou)})
        out["orders"][title] = res
    if not orders:
        out["note"] = "No held-out fabric had enough images for this experiment."
    return out


# 4 --- fabric speed ------------------------------------------------------------------------------
def speed(name: str, df: pd.DataFrame, cfg: dict) -> dict:
    """Two limits: blur during the exposure (measured recall loss) and frames per second (measured latency)."""
    ins, iou = cfg["inspection"], cfg["evaluation"]["hit_iou"]
    part = df[(df["role"] == "test_seen") & (df["n_defects"] > 0)]
    first = read_image(part["image"].iloc[0])
    mm_px, blur = ins["field_of_view_mm"] / first.shape[0], [0, 1, 2, 3, 4, 6, 8, 12, 16]
    out = {"assumptions": {"field_of_view_mm": ins["field_of_view_mm"], "exposure_s": ins["exposure_s"],
                           "camera_fps": 30, "overlap": ins["overlap"], "min_hits": ins["min_hits"],
                           "accepted_recall_loss": 0.05, "mm_per_px": round(mm_px, 3)}, "models": {}}
    for kind, d in load_pair(name).items():
        lat = latency(d.detect, [read_image(p) for p in part["image"].head(20)])
        curve = []
        for px in blur:
            s = score(predict(d.detect, part, lambda im, px=px: motion_blur(im, px)), d.threshold, iou)
            curve.append({"blur_px": px, "speed_m_min": round(px * mm_px / ins["exposure_s"] / 1000 * 60, 1),
                          "recall": s["recall"], "recall_ci": s["recall_ci"]})
        ok = 0
        for c in curve:  # last point before recall first drops by more than 5%
            if c["recall"] < 0.95 * curve[0]["recall"]:
                break
            ok = c["speed_m_min"]
        interval = max(lat["median_ms"] / 1000, 1 / 30)
        step_mm = ins["field_of_view_mm"] * (1 - ins["overlap"]) / ins["min_hits"]
        frame_limit = round(step_mm / interval / 1000 * 60, 1)
        out["models"][kind] = {"latency": lat, "blur_curve": curve, "blur_limit_m_min": ok,
                               "frame_rate_limit_m_min": frame_limit, "max_speed_m_min": min(ok, frame_limit)}
    return out


# 5 --- whole rolls -------------------------------------------------------------------------------
def make_roll_video(path: Path, seed: int, fabric: syn.Fabric, metres_per_minute: float, cfg: dict, n_defects=12,
                    size=416, length_px=5200, fps=25, wobble=0.0) -> list[dict]:
    """Synthetic fabric moving down past a fixed camera. Returns the true defects in roll coordinates.
    `wobble` varies the speed, as when fabric is pulled by hand."""
    rng = np.random.default_rng([seed, 5])
    strip, boxes = syn.make_roll(rng, fabric, size, length_px, n_defects)
    mm_px = cfg["inspection"]["field_of_view_mm"] / size
    px_frame = metres_per_minute * 1000 / 60 / mm_px / fps
    path.parent.mkdir(parents=True, exist_ok=True)
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (size, size))
    top, i = float(length_px - size), 0
    while top >= 0:
        frame = cv2.getRectSubPix(strip, (size, size), (size / 2 - 0.5, top + size / 2 - 0.5))
        frame = motion_blur(frame, px_frame * fps * cfg["inspection"]["exposure_s"])
        noise = rng.normal(0, 2, frame.shape)
        video.write(np.clip(frame + noise, 0, 255).astype(np.uint8))
        top -= px_frame * (1 + wobble * np.sin(i / 9))
        i += 1
    video.release()
    return [{"category": syn.CLASSES[c], "position_m": (length_px - (y1 + y2) / 2) * mm_px / 1000,
             "half_mm": (y2 - y1) / 2 * mm_px, "across_mm": (x1 + x2) / 2 * mm_px, "half_width_mm": (x2 - x1) / 2 * mm_px}
            for c, x1, y1, x2, y2 in boxes]


def match_roll(truth: list[dict], found: list[dict], slack_mm=15) -> dict:
    """One-to-one matching of roll records to true defects by position."""
    free, errors, right = list(found), [], 0
    for t in truth:
        near = [f for f in free if abs(f["position_m"] - t["position_m"]) * 1000 <= t["half_mm"] + slack_mm
                and abs(f["across_mm"] - t["across_mm"]) <= t["half_width_mm"] + slack_mm]
        if near:
            f = min(near, key=lambda f: abs(f["position_m"] - t["position_m"]))
            free.remove(f)
            errors.append(abs(f["position_m"] - t["position_m"]) * 1000)
            right += f["category"] == t["category"]
    return {"true_defects": len(truth), "found": len(errors), "extra_records": len(free), "right_category": right,
            "median_position_error_mm": round(float(np.median(errors)), 1) if errors else None}


def rolls(name: str, df: pd.DataFrame, cfg: dict) -> dict:
    """The complete inspection (detector + position tracking + counting) on synthetic rolls with known defects."""
    from knitcheck.inspection.session import InspectionSession
    from knitcheck.inspection.sources import FileSource

    fabrics = {"Seen fabric (navy jersey)": syn.Fabric("navy", "jersey", "solid", 6.5),
               "Unseen fabric (teal pique)": syn.Fabric("teal", "pique", "solid", 6.5)}
    out = {"evaluated_with": "synthetic roll videos, position measured from the images", "rolls": []}
    for k, (title, fabric) in enumerate(fabrics.items()):
        for v, wobble in ((10, 0.0), (20, 0.0), (15, 0.5)):
            path = ROOT / "runs" / "rolls" / f"{k}_{v}_{wobble}.mp4"
            truth = make_roll_video(path, 200 + k, fabric, v, cfg, wobble=wobble)
            for kind, d in load_pair(name).items():
                s = InspectionSession(FileSource(str(path)), d, cfg)
                s.run()
                if s.error:
                    raise RuntimeError(s.error)
                out["rolls"].append({"fabric": title, "speed_m_min": v, "speed_varies": bool(wobble), "model": kind,
                                     **match_roll(truth, s.result["defects"]),
                                     "true_length_m": round(5200 * cfg["inspection"]["field_of_view_mm"] / 416 / 1000, 3),
                                     "measured_length_m": s.result["roll"]["length_m"]})
    return out


# 6 --- a first look at real photographs ----------------------------------------------------------
def external(name: str, folder: Path, cfg: dict) -> dict:
    """github.com/msminhas93/FabricDefect (MIT): 24 real woven/knit photos, one masked defect each, no clean images."""
    folder, records = Path(folder) / "FabricDataset", {"yolo": [], "anomaly": []}
    pair, skipped = load_pair(name), 0
    for image in sorted((folder / "Images").iterdir()):
        masks = [m for m in (folder / "Masks").iterdir() if m.stem.lower().replace("mask", "").strip("_") ==
                 image.stem.lower().replace("fabric", "").strip("_") or m.stem == image.stem]
        img = read_image(image)
        mask = cv2.imread(str(masks[0]), 0) if masks else None
        if img is None or mask is None or not (mask > 127).any():
            skipped += 1
            continue
        ys, xs = np.where(mask > 127)
        truth = [(0, float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))]
        for kind, d in pair.items():
            records[kind].append({"truth": truth, "found": [(x.category, x.confidence, *x.box) for x in d.detect(img)]})
    keep = ("images", "defects", "predictions", "precision", "recall", "recall_ci", "missed_defect_rate")
    res = {k: score(r, pair[k].threshold, cfg["evaluation"]["hit_iou"]) for k, r in records.items()}
    return {"dataset": "msminhas93/FabricDefect (MIT licence)", "skipped": skipped,
            "note": "Real photographs of other fabrics. No defect-free images, so no false positive rate; "
                    "categories do not match, so only location is scored.",
            "models": {k: {m: v[m] for m in keep} for k, v in res.items()}}
