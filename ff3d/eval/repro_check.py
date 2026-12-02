"""T13 reproduction check: regenerated runs (runs/test/T13r/<run>) vs. the logged metrics (results/runs/test/<run>).
Pass per set and run: |APD - logged| <= 0.002 and |EPE - logged| <= 2 % (its pre-registration).
  python -m ff3d.eval.repro_check --new runs/test/T13r --old results/runs/test --out <json>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

TOL_APD, TOL_EPE = 0.002, 0.02


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--old", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    new, old = Path(args.new), Path(args.old)
    res, ok_all = {}, True
    for f in sorted(new.rglob("metrics_*.json")):
        rel = f.relative_to(new)
        g = old / rel
        if not g.exists():
            res[str(rel)] = {"status": "no logged file"}
            ok_all = False
            continue
        a, b = json.loads(f.read_text())["summary"], json.loads(g.read_text())["summary"]
        d_apd = a["APD"] - b["APD"]
        r_epe = a["EPE"] / b["EPE"] - 1
        ok = abs(d_apd) <= TOL_APD and abs(r_epe) <= TOL_EPE and a["num_sequences"] == b["num_sequences"]
        ok_all &= ok
        res[str(rel)] = {"pass": ok, "APD_new": a["APD"], "APD_logged": b["APD"], "dAPD": d_apd,
                         "EPE_rel": r_epe, "dAPD_dyn": a["APD_dyn"] - b["APD_dyn"],
                         "n": [a["num_sequences"], b["num_sequences"]]}
        print(f"{str(rel):50s} APD {a['APD']:.4f} vs {b['APD']:.4f} ({d_apd:+.4f})  EPE {r_epe:+.2%}  "
              f"n {a['num_sequences']}/{b['num_sequences']}  {'PASS' if ok else 'FAIL'}", flush=True)
    Path(args.out).write_text(json.dumps({"all_pass": ok_all, "runs": res}, indent=1))
    print("ALL PASS" if ok_all else "SOME FAIL")


if __name__ == "__main__":
    main()
