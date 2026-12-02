"""How interpolation-friendly is a benchmark? Ground-truth-only analysis (no model involved).

For every sequence, keep the ground-truth 3D tracks at K frames spread evenly over the clip (first and last included),
interpolate them linearly in time to every frame, and score the result against the full ground truth with the
protocol's thresholds (no scale alignment needed: same coordinates). APD of this "oracle interpolation" = the best an
interpolating method could reach with perfect predictions at the K frames. Optionally correlate, per sequence, the
oracle-interpolation APD with the APD difference between two runs (e.g. memory windows - uniform-K).
Usage: python -m ff3d.eval.interp_oracle --sets name:gt_dir:T ... --K 32 64 --pairs runA:runB ... --out <json>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ff3d.data import tapvid_npz
from ff3d.metrics.track3d import THRESHOLDS_M, apd


def oracle(gt: np.ndarray, K: int) -> float:
    T = len(gt)
    keep = np.unique(np.linspace(0, T - 1, K).round().astype(int))
    valid = np.isfinite(gt).all(-1)
    g = np.nan_to_num(gt)
    out = np.empty_like(g)
    for i in range(g.shape[1]):
        ok = valid[keep, i]
        if ok.sum() < 2:
            out[:, i] = np.nan
            continue
        for c in range(3):
            out[:, i, c] = np.interp(np.arange(T), keep[ok], g[keep[ok], i, c])
    err = np.where(valid & np.isfinite(out).all(-1), np.linalg.norm(out - g, axis=-1), np.nan)
    return apd(err, THRESHOLDS_M)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", required=True, help="name:gt_dir:num_frames")
    ap.add_argument("--K", nargs="+", type=int, default=[32, 64])
    ap.add_argument("--pairs", nargs="*", default=[], help="set_name=runA_dir:runB_dir (APD(A) - APD(B) per sequence)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = {}
    for spec in args.sets:
        name, gdir, T = spec.split(":")
        per = {}
        for f in sorted(Path(gdir).glob("*.npz")):
            seq = tapvid_npz.load(str(f), int(T))
            idx, _ = tapvid_npz.first_frame_queries(seq)
            if len(idx) == 0:
                continue
            gt = seq.tracks_ref0[:, idx]
            per[f.stem] = {f"K{K}": oracle(gt, K) for K in args.K}
        res[name] = {"per_sequence": per,
                     "mean": {f"K{K}": float(np.mean([v[f"K{K}"] for v in per.values()])) for K in args.K}}
        print(name, {k: round(v, 3) for k, v in res[name]["mean"].items()}, flush=True)
    for p in args.pairs:
        name, runs = p.split("=")
        a, b = runs.split(":")
        A = json.loads((Path(a) / f"metrics_{name}.json").read_text())["per_sequence"]
        B = json.loads((Path(b) / f"metrics_{name}.json").read_text())["per_sequence"]
        per = res[name]["per_sequence"]
        keys = [k for k in per if k in A and k in B]
        d = np.array([A[k]["all"]["APD"] - B[k]["all"]["APD"] for k in keys])
        for K in args.K:
            o = np.array([per[k][f"K{K}"] for k in keys])
            r = float(np.corrcoef(o, d)[0, 1]) if len(keys) > 2 else float("nan")
            res[name][f"corr_K{K}_{Path(a).name}-{Path(b).name}"] = {"pearson_r": r, "n": len(keys)}
            print(name, f"K{K}", Path(a).name, "-", Path(b).name, "r =", round(r, 3), "n =", len(keys), flush=True)
    Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
