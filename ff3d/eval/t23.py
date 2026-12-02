"""T23 (its pre-registration): M interleaved uniform grids vs. uniform-K (same job and GPU) and memory
windows (Tab. 1 runs), test sets.

World frame by the T13 code (`ff3d.eval.t13.run_set`) plus survival (`ff3d.eval.t20.score`); each frame's camera by the
T14 code (`ff3d.eval.t14.run_set`, T14 runs for uniform-K and windows). Paired bootstrap 10k, seed 0. Pre-registered
checks P-T23a..d on the paired mean differences. Models whose selected M is 1 are absent.
  python -m ff3d.eval.t23 --root runs/test --out <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ff3d.data import tapvid_npz
from ff3d.eval import t13, t14
from ff3d.eval.hard_tracks import bootstrap
from ff3d.eval.t20 import score as score20

RUN = {"UQ": "T23_uq", "OD": "T23_od"}


def timing(d: Path) -> float | None:
    s = [float(np.load(f)["seconds"]) for f in sorted(d.glob("*.npz"))]
    return float(np.mean(s)) if s else None


def survival_pairs(name: str, cfg: dict, pairs: list) -> dict:
    per = {lab: {} for lab in cfg["runs"]}
    for f in sorted(Path(cfg["gt"]).glob("*.npz")):
        avail = {lab: Path(d) / "pred" / name / f.name for lab, d in cfg["runs"].items()}
        avail = {lab: p for lab, p in avail.items() if p.exists()}
        if not avail:
            continue
        seq = tapvid_npz.load(str(f), cfg["T"], decode_all=False)
        gt, masks = None, None
        for lab, p in avail.items():
            pr = np.load(p)
            if gt is None:
                gt = seq.tracks_ref0[:, pr["query_idx"]].astype(np.float64)
                masks, _ = t13.sequence_masks(gt)
            per[lab][f.stem] = score20(gt, pr["traj"].astype(np.float64), masks)["Survival"]
    out = {"summary": {lab: (float(np.mean(list(d.values()))) if d else None) for lab, d in per.items()}}
    for a, b in pairs:
        q = sorted(set(per[a]) & set(per[b]))
        out[f"{a} - {b}"] = bootstrap([per[a][s] - per[b][s] for s in q])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/test")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = Path(args.root)
    sel = json.loads((root / "T23_select" / "selected.json").read_text())["selected"]
    models = [m for m in RUN if sel[m] > 1]
    spec20 = json.loads(Path("configs/t20_spec.json").read_text())
    spec14 = json.loads(Path("configs/t14_spec.json").read_text())
    res = {"M": sel, "world": {}, "camera": {}}
    pairs = [p for m in models for p in ((f"{m} multi", f"{m} uniform"), (f"{m} multi", f"{m} windows"),
                                         (f"{m} uniform", f"{m} uniform tab1"))]
    for name, s in spec20.items():
        runs = {}
        for m in models:
            runs.update({f"{m} multi": str(root / RUN[m] / "multi"), f"{m} uniform": str(root / RUN[m] / "uniform"),
                         f"{m} windows": s["runs"][f"{m} windows"], f"{m} uniform tab1": s["runs"][f"{m} uniform"]})
        cfg = {"gt": s["gt"], "T": s["T"], "runs": runs, "pairs": pairs}
        r = t13.run_set(name, cfg)
        r["survival"] = survival_pairs(name, cfg, pairs)
        r["timing"] = {lab: timing(Path(d) / "pred" / name) for lab, d in runs.items()}
        res["world"][name] = r
        for a, b in pairs:
            for k in ("all", "hardK32", "BI_K32"):
                bt = r["bootstrap"].get(f"{a} - {b} / {k}")
                if bt and bt["ci95"]:
                    print(f"{name:12s} {a} - {b} / {k}: {bt['mean_diff']:+.4f} [{bt['ci95'][0]:+.4f}, {bt['ci95'][1]:+.4f}]",
                          flush=True)
    cpairs = [p for m in models for p in ((f"{m} multi", f"{m} uniform"), (f"{m} multi", f"{m} windows"))]
    for name, s in spec14.items():
        runs = {}
        for m in models:
            runs.update({f"{m} multi": str(root / RUN[m] / "multi"), f"{m} uniform": s["runs"][f"{m} uniform"],
                         f"{m} windows": s["runs"][f"{m} windows"]})
        res["camera"][name] = r = t14.run_set(name, {"gt": s["gt"], "T": s["T"], "runs": runs, "pairs": cpairs})
        for lab, sm in r["summary"].items():
            if sm:
                print(name, lab, {k: round(v, 3) for k, v in sm.items() if isinstance(v, float)}, flush=True)
    md = lambda s, p: (res["world"][s]["bootstrap"].get(p) or {}).get("mean_diff")   # noqa: E731
    pre = {}
    if "OD" in models:
        x = md("po_test2000", "OD multi - OD windows / all")
        pre["P-T23a"] = {"diff": x, "confirmed": x is not None and x >= -t13.MARGIN}
    else:
        pre["P-T23a"] = {"diff": None, "confirmed": None, "note": "OpenD4RT selected M = 1, no test"}
    b = {f"{m} {s}": md(s, f"{m} multi - {m} uniform / BI_K32") for m in models for s in ("po_test1000", "po_test2000")}
    pre["P-T23b"] = {"cases": b, "confirmed": bool(b) and all(v is not None and v >= 0.05 for v in b.values())}
    c = {f"{m} {s}": md(s, f"{m} multi - {m} uniform / all") for m in models for s in spec20}
    pre["P-T23c"] = {"cases": c, "confirmed": bool(c) and all(v is not None and v >= -t13.MARGIN for v in c.values())}
    d = {}
    for m in models:
        cm = res["camera"]["adtlong1000"]["pairs"]
        gain = cm[f"{m} multi - {m} uniform"]["delta2d_avg"]["mean_diff"]
        sm = res["camera"]["adtlong1000"]["summary"]
        gap = sm[f"{m} windows"]["delta2d_avg"] - sm[f"{m} uniform"]["delta2d_avg"]
        d[m] = {"gain": gain, "gap": gap, "holds": gain >= 0.5 * gap}
    pre["P-T23d"] = {"cases": d, "confirmed": bool(d) and all(v["holds"] for v in d.values())}
    res["preregistered"] = pre
    print(json.dumps(pre, indent=1), flush=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "t23.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
