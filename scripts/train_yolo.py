"""Train Model A (YOLO) on a prepared dataset:  python scripts/train_yolo.py --data synthetic"""
from pathlib import Path

from _common import load_config, parser

from knitcheck.data import manifest
from knitcheck.training import yolo

p = parser(__doc__)
p.add_argument("--data", default="synthetic", help="name of a folder under data/")
p.add_argument("--epochs", type=int)

if __name__ == "__main__":
    a = p.parse_args()
    cfg = load_config(a.config)
    df = manifest.load(Path(cfg["data"]["root"]) / a.data)
    print("Saved", yolo.train(df, cfg, a.data, epochs=a.epochs))
