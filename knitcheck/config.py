from __future__ import annotations

import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "configs" / "default.yaml"
MODELS = ROOT / "models_store"
RESULTS = ROOT / "results"


def _merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path | None = None) -> dict:
    """Defaults, overridden by the given file."""
    cfg = yaml.safe_load(DEFAULT.read_text())
    if path and Path(path).resolve() != DEFAULT:
        cfg = _merge(cfg, yaml.safe_load(Path(path).read_text()))
    root = Path(cfg["data"]["root"])
    cfg["data"]["root"] = str(root if root.is_absolute() else ROOT / root)
    return cfg
