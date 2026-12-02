"""T17 selection (its pre-registration): per model and budget, the (rho, stat) with the highest mean APD
over PO-valA-500 and -1000; ties -> rho = 1/2, then mean.
  python scripts/repro/t17_select.py --runs runs/test/T17_select_uq runs/test/T17_select_od --out runs/test/T17_select"""

import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs=2, required=True, help="the UniQuery4R and the OpenD4RT selection runs")
ap.add_argument("--out", required=True)
args = ap.parse_args()
RUNS = dict(zip(("uq", "od"), map(Path, args.runs)))
GRID = [(r, s) for r in ("0.25", "0.5") for s in ("mean", "p90")]
BUDGETS = {"uq": (64, 80), "od": (32, 48)}
out = {"mean_apd_valA": {}, "selected": {}}
for m, Ks in BUDGETS.items():
    for K in Ks:
        key = f"{m}_K{K}"
        apd = {f"{r}:{s}": sum(json.loads((RUNS[m] / f"{key}_{r}_{s}" / f"metrics_valA{T}.json").read_text())["summary"]["APD"]
                                for T in (500, 1000)) / 2 for r, s in GRID}
        out["mean_apd_valA"][key] = apd
        out["selected"][key] = min(apd, key=lambda c: (-round(apd[c], 6), c.split(":")[0] != "0.5", c.split(":")[1] != "mean"))
Path(args.out).mkdir(parents=True, exist_ok=True)
(Path(args.out) / "selected.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out))
