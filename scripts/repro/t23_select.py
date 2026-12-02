"""T23 selection (its pre-registration): per model, the smallest M whose mean APD over PO-valA-500 and
-1000 is within 0.005 of the best M.
  python scripts/repro/t23_select.py --out runs/test/T23_select"""

import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
args = ap.parse_args()
out = {"mean_apd_valA": {}, "selected": {}}
for m in ("uq", "od"):
    run = Path(f"runs/test/T23_select_{m}")
    apd = {M: sum(json.loads((run / f"M{M}" / f"metrics_valA{T}.json").read_text())["summary"]["APD"]
                  for T in (500, 1000)) / 2 for M in (1, 2, 4, 8)}
    best = max(apd.values())
    out["mean_apd_valA"][m.upper()] = apd
    out["selected"][m.upper()] = min(M for M, a in apd.items() if a >= best - 0.005)
Path(args.out).mkdir(parents=True, exist_ok=True)
(Path(args.out) / "selected.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out))
