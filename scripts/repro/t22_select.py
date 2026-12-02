"""T22 step 1 (its pre-registration): eligible = all 16 PO-valA clips (500 + 1000 frames) completed under
the cap; selected = eligible variant with the higher mean APD over the 16 clips (tie: off200); none eligible -> null.
  python scripts/repro/t22_select.py --run runs/test/T22_select"""

import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
run = Path(ap.parse_args().run)
res = {}
for v in ("off200", "online"):
    per, n_gt = [], 0
    for T in (500, 1000):
        f = run / v / f"metrics_valA{T}.json"
        if not f.exists():
            continue
        m = json.loads(f.read_text())
        n_gt += m["summary"]["num_gt_files"]
        per += [s["all"]["APD"] for s in m["per_sequence"].values()]
    res[v] = {"completed": len(per), "clips": n_gt, "mean_APD": float(np.mean(per)) if per else None,
              "eligible": n_gt == 16 and len(per) == 16}
elig = [v for v in ("off200", "online") if res[v]["eligible"]]
sel = max(elig, key=lambda v: (res[v]["mean_APD"], v == "off200")) if elig else None
out = {"variants": res, "selected": sel}
(run / "selected.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out))
