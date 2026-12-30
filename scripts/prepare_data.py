"""Prepare a dataset.

  python scripts/prepare_data.py synthetic
  python scripts/prepare_data.py fabrid --src path/to/FabriD.zip
  python scripts/prepare_data.py local  --src path/to/mill_samples
  python scripts/prepare_data.py merge  --names fabrid local --out combined
"""
from _common import load_config, parser

from knitcheck.data import importers, manifest
from knitcheck.data.build_synthetic import build

p = parser(__doc__)
p.add_argument("source", choices=["synthetic", "fabrid", "local", "merge"])
p.add_argument("--src")
p.add_argument("--names", nargs="+", default=["fabrid", "local"])
p.add_argument("--out", default="combined")

if __name__ == "__main__":
    a = p.parse_args()
    cfg = load_config(a.config)
    if a.source in ("fabrid", "local") and not a.src:
        p.error("--src is required")
    if a.source == "synthetic":
        df = build(cfg)
    elif a.source == "fabrid":
        df = importers.import_yolo_export(a.src, cfg)
    elif a.source == "local":
        df = importers.import_local(a.src, cfg)
    else:
        df = importers.merge(a.names, cfg, a.out)
    print(manifest.summary(df).to_string(index=False))
