"""Train Model B (PatchCore) on defect-free images only:  python scripts/train_anomaly.py --data synthetic"""
from pathlib import Path

from _common import load_config, parser

from knitcheck.data import manifest
from knitcheck.training import anomaly

p = parser(__doc__)
p.add_argument("--data", default="synthetic", help="name of a folder under data/")

if __name__ == "__main__":
    a = p.parse_args()
    cfg = load_config(a.config)
    print("Saved", anomaly.train(manifest.load(Path(cfg["data"]["root"]) / a.data), cfg, a.data))
