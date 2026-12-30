"""PatchCore fitting (Model B). Only images without any defect are ever read here."""
from __future__ import annotations

import time

from knitcheck.config import MODELS
from knitcheck.data.preprocess import read_image
from knitcheck.models.card import write_card
from knitcheck.models.patchcore import PatchCore


def train(df, cfg: dict, name: str):
    a = cfg["anomaly"]
    good = df[df["n_defects"] == 0]
    fit = good[good["role"] == "train"]
    fit = fit.sample(min(len(fit), a["max_train_images"]), random_state=cfg["seed"])
    val = good[good["role"] == "val"]
    if len(fit) < 10 or len(val) < 10:
        raise ValueError(f"too few defect-free images (train {len(fit)}, val {len(val)}); need at least 10 of each")
    start = time.time()
    model = PatchCore(a["imgsz"], cfg["data"]["illumination"])
    model.fit((read_image(p) for p in fit["image"]), a["bank_size"], a["candidate_patches"], a["lighting_augment"], cfg["seed"])
    model.calibrate([read_image(p) for p in val["image"]], a["threshold_quantile"])
    out = MODELS / name / "anomaly"
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / "patchcore.pt")
    write_card(out, "anomaly", df, cfg, base="ResNet-18 (ImageNet)", imgsz=a["imgsz"], n_train=len(fit),
               bank_size=len(model.bank), threshold=model.threshold, threshold_quantile=a["threshold_quantile"],
               n_calibration=len(val), fit_seconds=round(time.time() - start, 1))
    return out
