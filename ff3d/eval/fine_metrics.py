"""T06-A: APD at fine thresholds, on all and on dynamic points, for saved predictions and for the ground-truth
interpolation oracle (no model). Same single global median-norm scale as the protocol.

  python -m ff3d.eval.fine_metrics --spec specs.json --out <json>
specs.json: {"<set>": {"gt": "<dir>", "T": <int>, "runs": {"<label>": "<run dir with pred/<set>/>"}}}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ff3d.data import tapvid_npz
from ff3d.metrics.track3d import median_scale

THR = {"std": (0.1, 0.3, 0.5, 1.0), "0.02": (0.02,), "0.05": (0.05,), "0.1": (0.1,)}
KS = (8, 16, 32, 64, 128)


def apd_sets(err: np.ndarray, dyn: np.ndarray) -> dict:
    out = {}
    for part, mask in (("all", np.ones(err.shape[1], bool)), ("dyn", dyn)):
        e = err[:, mask]
        e = e[np.isfinite(e)]
        for name, th in THR.items():
            out[f"{part}@{name}"] = float(np.mean([(e < t).mean() for t in th])) if e.size else float("nan")
    return out


def interp(gt: np.ndarray, K: int) -> np.ndarray:
    T = len(gt)
    keep = np.unique(np.linspace(0, T - 1, K).round().astype(int))
    valid = np.isfinite(gt).all(-1)
    out = np.full_like(gt, np.nan)
    for i in range(gt.shape[1]):
        ok = valid[keep, i]
        if ok.sum() >= 2:
            for c in range(3):
                out[:, i, c] = np.interp(np.arange(T), keep[ok], gt[keep[ok], i, c])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    spec = json.loads(Path(args.spec).read_text())
    res = {}
    for s, cfg in spec.items():
        per = {"oracle": {f"K{K}": [] for K in KS}, **{lab: [] for lab in cfg["runs"]}}
        for f in sorted(Path(cfg["gt"]).glob("*.npz")):
            seq = tapvid_npz.load(str(f), cfg["T"])
            idx, _ = tapvid_npz.first_frame_queries(seq)
            if len(idx) == 0:
                continue
            gt_full = seq.tracks_ref0[:, idx]
            dyn_full = np.nansum(np.linalg.norm(np.diff(gt_full, axis=0), axis=-1), axis=0) > 0.01
            for K in KS:
                o = interp(gt_full, K)
                err = np.where(np.isfinite(gt_full).all(-1), np.linalg.norm(o - gt_full, axis=-1), np.nan)
                per["oracle"][f"K{K}"].append(apd_sets(err, dyn_full))
            for lab, run in cfg["runs"].items():
                pf = Path(run) / "pred" / s / f"{f.stem}.npz"
                if not pf.exists():
                    continue
                pr = np.load(pf)
                gt = seq.tracks_ref0[:, pr["query_idx"]]
                dyn = np.nansum(np.linalg.norm(np.diff(gt, axis=0), axis=-1), axis=0) > 0.01
                pred = pr["traj"].astype(np.float64)
                valid = np.isfinite(gt).all(-1) & np.isfinite(pred).all(-1)
                sc = median_scale(np.nan_to_num(pred), np.nan_to_num(gt), valid)
                err = np.where(valid, np.linalg.norm(sc * np.nan_to_num(pred) - np.nan_to_num(gt), axis=-1), np.nan)
                per[lab].append(apd_sets(err, dyn))
        mean = lambda rows: {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]} if rows else {}
        res[s] = {"oracle": {K: mean(v) for K, v in per["oracle"].items()},
                  **{lab: {**mean(per[lab]), "n": len(per[lab])} for lab in cfg["runs"]}}
        for lab in ["oracle"] + list(cfg["runs"]):
            r = res[s][lab]["K32"] if lab == "oracle" else res[s][lab]
            print(f"{s:12s} {lab:18s} all@std {r.get('all@std', float('nan')):.3f} dyn@std {r.get('dyn@std', float('nan')):.3f} "
                  f"dyn@0.05 {r.get('dyn@0.05', float('nan')):.3f} dyn@0.02 {r.get('dyn@0.02', float('nan')):.3f}", flush=True)
    Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
