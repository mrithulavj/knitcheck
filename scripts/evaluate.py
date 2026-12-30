"""Run the experiments and write results/<model>/<experiment>.json

  python scripts/evaluate.py --model synthetic --data synthetic                     # everything
  python scripts/evaluate.py --model fabrid --data fabrid --only comparison speed
  python scripts/evaluate.py --model synthetic --only external --external data/external/FabricDefect

`--model` is a folder in models_store/, `--data` a folder in data/. They may differ, e.g. to test
synthetic-trained models on FabriD: results then go to results/<model>_on_<data>/.
Close other programs while this runs, otherwise the timing figures are wrong.
"""
from pathlib import Path

from _common import load_config, parser

from knitcheck.data import manifest
from knitcheck.evaluation import experiments as ex

ALL = ["comparison", "lighting", "adaptation", "speed", "rolls"]
p = parser(__doc__)
p.add_argument("--model", default="synthetic")
p.add_argument("--data", help="default: same as --model")
p.add_argument("--only", nargs="+", choices=[*ALL, "external"], default=ALL)
p.add_argument("--external", help="clone of github.com/msminhas93/FabricDefect")

if __name__ == "__main__":
    a = p.parse_args()
    cfg, data = load_config(a.config), a.data or a.model
    out = a.model if data == a.model else f"{a.model}_on_{data}"
    for e in a.only:
        if e == "external":
            if not a.external:
                p.error("--external is required")
            print("Wrote", ex.write(a.model, e, "real photographs (24)", ex.external(a.model, a.external, cfg)))
            continue
        df = manifest.load(Path(cfg["data"]["root"]) / data)
        source = "synthetic" if e == "rolls" else "+".join(sorted(df["source"].unique()))
        extra = {"data_name": data} if e == "comparison" else {}
        print("Wrote", ex.write(out, e, source, getattr(ex, e)(a.model, df, cfg, **extra)), flush=True)
