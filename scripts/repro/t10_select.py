"""T10 step 2 selection (its pre-registration): highest mean APD over PO-valA-500 and -1000; ties -> smaller K / L.
  python scripts/repro/t10_select.py --run runs/test/T10_select   (writes <run>/selected.json)"""

import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
args = ap.parse_args()
run = Path(args.run)


def apd(d):
    return sum(json.loads((run / d / f"metrics_valA{T}.json").read_text())["summary"]["APD"] for T in (500, 1000)) / 2


grid = {"uniform": {K: apd(f"uniform{K}") for K in (16, 32, 64, 128)},
        "memwin": {L: apd(f"memwin_L{L}_M8") for L in (16, 32)}}
pick = {k: min(v, key=lambda x: (-round(v[x], 6), x)) for k, v in grid.items()}
out = {"mean_apd_valA": grid, "uniform_K": pick["uniform"], "memwin_L": pick["memwin"], "memwin_M": 8}
(run / "selected.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out))
