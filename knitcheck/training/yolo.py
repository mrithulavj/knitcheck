"""YOLO training (Model A)."""
from __future__ import annotations

import shutil
from pathlib import Path

from knitcheck.config import MODELS, ROOT
from knitcheck.data import manifest
from knitcheck.models.card import write_card


def _yolo(weights):
    from ultralytics import YOLO, settings

    settings.update({"sync": False})  # no usage statistics
    return YOLO(str(weights))


def pretrained(name: str) -> Path:
    """COCO weights, fetched once from the Ultralytics GitHub release."""
    path = MODELS / "pretrained" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def train(df, cfg: dict, name: str, weights: str | Path | None = None, epochs: int | None = None,
          out: Path | None = None, train_role: str = "train", **overrides) -> Path:
    """Trains, copies the best checkpoint to models_store/<name>/yolo and writes its card."""
    y = cfg["yolo"]
    work = ROOT / "runs" / name
    data = manifest.write_yolo_yaml(df, work / "dataset", train_role=train_role)
    model = _yolo(weights or pretrained(y["weights"]))
    args = dict(data=str(data), epochs=epochs or y["epochs"], imgsz=y["imgsz"], batch=y["batch"], seed=cfg["seed"],
                project=str(work), name="train", exist_ok=True, deterministic=True, plots=False, verbose=False,
                workers=2, patience=0, close_mosaic=5,
                **{k: y[k] for k in ("hsv_h", "hsv_s", "hsv_v", "fliplr", "flipud", "degrees", "scale", "mosaic")})
    model.train(**{**args, **overrides})
    out = out or MODELS / name / "yolo"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(work / "train" / "weights" / "best.pt", out / "weights.pt")
    shutil.copy(work / "train" / "results.csv", out / "training_curve.csv")
    write_card(out, "yolo", df, cfg, base=str(Path(str(weights or y["weights"])).name), epochs=args["epochs"],
               imgsz=y["imgsz"], n_train=int((df["role"] == train_role).sum()), confidence_threshold=0.25)
    return out
