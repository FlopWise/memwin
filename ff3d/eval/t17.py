"""T17 (its pre-registration): motion-adaptive keyframes vs. uniform-K at the same budget, test sets.

Metrics and pairs by the T13 code (`ff3d.eval.t13.run_set`: APD standard / 0.05 m, EPE, dynamic, strongly moving,
sliding hard 2 / 5 cm, K_ref-hard, BI; paired bootstrap 10k, seed 0, positive = adaptive better). Pairs: adaptive-K -
uniform-K for UniQuery4R (K 64, 80) and OpenD4RT (K 32, 48), all within one job and GPU. Also the mean seconds per
sequence (pass 1 included) and pass 1 alone. Pre-registered checks:
  P-T17a  budget K (UQ 64, OD 32): mean over the 9 sets of the APD difference >= 0 and no set below -0.012.
  P-T17b  sliding-hard 2 cm APD difference >= +0.01 on at least half of the sets where it is evaluable, both models.
  python -m ff3d.eval.t17 --root runs/test --out <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ff3d.eval.t13 import MARGIN, run_set

SETS = json.loads(Path("configs/t13_spec.json").read_text())   # gt dir and T of the 9 Tab. 1 sets
RUNS = {"UQ adaptive64": "T17_uq/adaptive64", "UQ uniform64": "T17_uq/uniform64",
        "UQ adaptive80": "T17_uq/adaptive80", "UQ uniform80": "T17_uq/uniform80",
        "OD adaptive32": "T17_od/adaptive32", "OD uniform32": "T17_od/uniform32",
        "OD adaptive48": "T17_od/adaptive48", "OD uniform48": "T17_od/uniform48"}
PAIRS = [("UQ adaptive64", "UQ uniform64"), ("UQ adaptive80", "UQ uniform80"),
         ("OD adaptive32", "OD uniform32"), ("OD adaptive48", "OD uniform48"),
         ("UQ uniform80", "UQ uniform64"), ("OD uniform48", "OD uniform32")]   # last two: what +16 uniform frames buy
AT_K = {"UQ": "UQ adaptive64 - UQ uniform64", "OD": "OD adaptive32 - OD uniform32"}


def timing(root: Path, run: str, name: str) -> dict:
    sec, p1 = [], []
    for f in sorted((root / run / "pred" / name).glob("*.npz")):
        d = np.load(f)
        sec.append(float(d["seconds"]))
        if "pass1_seconds" in d.files:
            p1.append(float(d["pass1_seconds"]))
    return {"sec": float(np.mean(sec)) if sec else None, "pass1_sec": float(np.mean(p1)) if p1 else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/test")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = Path(args.root)
    res = {"sets": {}}
    for name, s in SETS.items():
        cfg = {"gt": s["gt"], "T": s["T"], "runs": {lab: str(root / r) for lab, r in RUNS.items()}, "pairs": PAIRS}
        r = run_set(name, cfg)
        r["timing"] = {lab: timing(root, run, name) for lab, run in RUNS.items()}
        res["sets"][name] = r
        for a, b_ in PAIRS:
            p = f"{a} - {b_}"
            b = r["bootstrap"].get(f"{p} / all")
            if b and b["ci95"]:
                print(f"{name:12s} {p:32s} all {b['mean_diff']:+.4f} [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}]"
                      f" wins {b['wins']}", flush=True)
    pre = {}
    for model, p in AT_K.items():
        d = {n: res["sets"][n]["bootstrap"].get(f"{p} / all", {}).get("mean_diff") for n in SETS}
        hb = {n: res["sets"][n]["bootstrap"].get(f"{p} / slide2cm") for n in SETS}
        h = {n: b["mean_diff"] for n, b in hb.items() if b and b["ci95"]}          # >= 2 sequences with the subset
        mean = float(np.mean([v for v in d.values() if v is not None]))
        pre[model] = {"P-T17a": {"per_set": d, "mean": mean, "min": min(d.values()),
                                 "confirmed": bool(mean >= 0 and min(d.values()) >= -MARGIN)},
                      "P-T17b": {"per_set": h, "n_ge_0.01": sum(v >= 0.01 for v in h.values()), "n_sets": len(h)}}
        pre[model]["P-T17b"]["holds_for_model"] = 2 * pre[model]["P-T17b"]["n_ge_0.01"] >= len(h)
        print(model, json.dumps(pre[model]), flush=True)
    pre["P-T17a confirmed (both models)"] = all(pre[m]["P-T17a"]["confirmed"] for m in AT_K)
    pre["P-T17b confirmed (both models)"] = all(pre[m]["P-T17b"]["holds_for_model"] for m in AT_K)
    res["preregistered"] = pre
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "t17.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
