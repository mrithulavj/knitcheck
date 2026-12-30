"""Model cards: what a model was trained on travels with the weights, into the UI and every report."""
from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import torch

SOURCE_NOTES = {
    "synthetic": "Trained on SYNTHETIC rendered fabric only. Not validated on real fabric.",
    "fabrid": "Trained on real photographs (FabriD).",
    "local": "Trained on locally collected mill samples.",
    "mixed": "Trained on a mix of sources.",
}


def hardware() -> str:
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    name = platform.processor() or platform.machine()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                name = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return f"CPU: {name}, {torch.get_num_threads()} threads"


def write_card(folder: Path, kind: str, df, cfg: dict, **facts) -> dict:
    sources = sorted(df["source"].unique())
    if any(r.startswith("synthetic") for r in sources) and len(sources) > 1:
        source, note = "mixed", f"Trained on a mix of {', '.join(sources)}."
    else:
        source = sources[0] if len(sources) == 1 else "mixed"
        note = SOURCE_NOTES.get(source, f"Trained on {source}.")
    train = df[df["role"] == "train"]
    card = {
        "kind": kind, "trained_on": source, "note": note,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hardware": hardware(), "seed": cfg["seed"], "illumination": cfg["data"]["illumination"],
        "train_colours": sorted(train["colour"].unique()), "train_structures": sorted(train["structure"].unique()),
        **facts,
    }
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "card.json").write_text(json.dumps(card, indent=2))
    return card


def read_card(folder: Path) -> dict:
    return json.loads((Path(folder) / "card.json").read_text())


def update_card(folder: Path, **facts) -> dict:
    card = {**read_card(folder), **facts}
    (Path(folder) / "card.json").write_text(json.dumps(card, indent=2))
    return card
