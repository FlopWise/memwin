"""T11 step-1 flag (its pre-registration): exit 1 if any WorldTrack-64 prediction is non-finite or our APD is
> 5 points below UniQuery4R Tab. 4's SpatialTrackerV2 value on >= 2 of the 4 subsets.
  python scripts/repro/t11_gate.py --run runs/test/T11_step1"""

import argparse
import json
import sys
from pathlib import Path

LOWEST = {"pstudio_mini": 49.93, "po_mini": 53.45, "ds_mini": 54.34, "adt_mini": 69.39}
ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
run = Path(ap.parse_args().run)
rows, low, nonfinite = {}, 0, 0
for s, ref in LOWEST.items():
    m = json.loads((run / f"metrics_{s}.json").read_text())["summary"]
    apd = 100 * m["APD"]
    nonfinite += m["n_nonfinite_pred"]
    low += apd < ref - 5
    rows[s] = {"APD": round(apd, 2), "lowest_published": ref, "n_seq": m["num_sequences"], "n_gt": m["num_gt_files"]}
ok = nonfinite == 0 and low < 2
out = {"subsets": rows, "n_more_than_5_below": low, "nonfinite": nonfinite, "pass": ok}
(run / "gate.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out))
sys.exit(0 if ok else 1)
