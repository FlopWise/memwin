"""T07-D: cubic-spline vs linear interpolation for uniform-K (saved predictions) and for the ground-truth oracle.
The uniform-K predictions at the K encoded frames are exactly the saved trajectory at those frames (linear
interpolation passes through them); they are re-interpolated with scipy's natural cubic spline and re-scored with the
protocol's global scale. Thresholds: standard and 0.05 m; all and dynamic points.
  python -m ff3d.eval.spline_interp --spec <json> --out <json>
spec: {"<set>": {"gt": dir, "T": int, "runs": {"<label>": {"dir": run_dir, "K": int}}}}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from ff3d.data import tapvid_npz
from ff3d.metrics.track3d import THRESHOLDS_M, median_scale


def score(pred, gt):
    valid = np.isfinite(gt).all(-1) & np.isfinite(pred).all(-1)
    sc = median_scale(np.nan_to_num(pred), np.nan_to_num(gt), valid)
    err = np.where(valid, np.linalg.norm(sc * np.nan_to_num(pred) - np.nan_to_num(gt), axis=-1), np.nan)
    dyn = np.nansum(np.linalg.norm(np.diff(gt, axis=0), axis=-1), axis=0) > 0.01
    out = {}
    for part, m in (("all", np.ones(err.shape[1], bool)), ("dyn", dyn)):
        e = err[:, m]
        e = e[np.isfinite(e)]
        out[f"{part}@std"] = float(np.mean([(e < t).mean() for t in THRESHOLDS_M])) if e.size else float("nan")
        out[f"{part}@0.05"] = float((e < 0.05).mean()) if e.size else float("nan")
    return out


def spline(traj_k, keep, T):
    return CubicSpline(keep, traj_k, axis=0, bc_type="natural")(np.arange(T))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    spec = json.loads(Path(args.spec).read_text())
    res = {}
    for s, cfg in spec.items():
        rows = {f"{lab}/{kind}": [] for lab in cfg["runs"] for kind in ("linear", "cubic")}
        rows.update({f"GT K{K}/{kind}": [] for K in (32, 64) for kind in ("linear", "cubic")})
        for f in sorted(Path(cfg["gt"]).glob("*.npz")):
            seq = tapvid_npz.load(str(f), cfg["T"])
            T = len(seq.video)
            for lab, r in cfg["runs"].items():
                pf = Path(r["dir"]) / "pred" / s / f"{f.stem}.npz"
                if not pf.exists():
                    continue
                pr = np.load(pf)
                gt = seq.tracks_ref0[:, pr["query_idx"]]
                traj = pr["traj"].astype(np.float64)
                keep = np.unique(np.linspace(0, T - 1, r["K"]).round().astype(int))
                rows[f"{lab}/linear"].append(score(traj, gt))
                rows[f"{lab}/cubic"].append(score(spline(traj[keep], keep, T), gt))
            idx, _ = tapvid_npz.first_frame_queries(seq)
            gt_all = seq.tracks_ref0[:, idx]
            for K in (32, 64):
                keep = np.unique(np.linspace(0, T - 1, K).round().astype(int))
                gt = gt_all[:, np.isfinite(gt_all[keep]).all((0, 2))]  # tracks with ground truth at every kept frame
                if gt.shape[1] == 0:  # no track has ground truth at every kept frame in this clip
                    continue
                g = np.nan_to_num(gt)
                lin = np.stack([np.stack([np.interp(np.arange(T), keep, g[keep, i, c]) for c in range(3)], -1)
                                for i in range(g.shape[1])], 1)
                rows[f"GT K{K}/linear"].append(score(lin, gt))
                rows[f"GT K{K}/cubic"].append(score(spline(g[keep], keep, T), gt))
        res[s] = {k: {m: float(np.nanmean([x[m] for x in v])) for m in v[0]} for k, v in rows.items() if v}
        for k, v in res[s].items():
            print(f"{s:12s} {k:22s}", {m: round(x, 3) for m, x in v.items()}, flush=True)
    Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
