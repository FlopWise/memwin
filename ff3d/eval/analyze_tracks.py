"""Failure-mode breakdown of saved 3D-track predictions (Phase 2 observations).

For each sequence (same alignment as score_tracks: one global median-norm scale) report:
  - EPE vs. time (binned), separately for static and dynamic GT points (static error growth = chaining drift)
  - EPE by GT state at time t: visible / occluded-in-frame / out-of-frame
  - EPE in the 10 frames after a point re-appears, binned by how long it was unseen (identity after occlusion)
Writes one JSON with per-dataset aggregates (pooled over sequences, weighted by valid (t, i) pairs).

Usage: python -m ff3d.eval.analyze_tracks --gt '<glob>' --pred <dir> --num-frames 200 --out <json>
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ff3d.data import tapvid_npz
from ff3d.metrics.track3d import median_scale

GAP_BINS = [(1, 8), (8, 24), (24, 48), (48, 96), (96, 10**9)]


def in_frame(tracks_cam: np.ndarray, K_t: np.ndarray, hw) -> np.ndarray:
    z = tracks_cam[..., 2]
    uv = np.einsum("tij,tnj->tni", K_t, tracks_cam)
    u, v = uv[..., 0] / np.maximum(z, 1e-9), uv[..., 1] / np.maximum(z, 1e-9)
    return (z > 0) & (u >= 0) & (u < hw[1]) & (v >= 0) & (v < hw[0])


def analyze(seq, pred, idx, n_time_bins=10):
    gt = seq.tracks_ref0[:, idx]
    vis = seq.visibility[:, idx]
    inside = in_frame(seq.tracks_cam[:, idx], seq.K_t, seq.video.shape[1:3])
    valid = np.isfinite(gt).all(-1) & np.isfinite(pred).all(-1)
    s = median_scale(np.nan_to_num(pred), np.nan_to_num(gt), valid)
    err = np.where(valid, np.linalg.norm(s * np.nan_to_num(pred) - np.nan_to_num(gt), axis=-1), np.nan)
    T = len(gt)
    dyn = np.nansum(np.linalg.norm(np.diff(gt, axis=0), axis=-1), axis=0) > 0.01

    acc = defaultdict(lambda: [0.0, 0])  # key -> [sum_err, count]

    def add(key, e):
        e = e[np.isfinite(e)]
        acc[key][0] += float(e.sum())
        acc[key][1] += int(e.size)

    edges = np.linspace(0, T, n_time_bins + 1).astype(int)
    for b in range(n_time_bins):
        sl = slice(edges[b], edges[b + 1])
        add(f"time{b}/static", err[sl][:, ~dyn])
        add(f"time{b}/dynamic", err[sl][:, dyn])
    add("state/visible", err[vis])
    add("state/occluded", err[~vis & inside])
    add("state/out_of_frame", err[~vis & ~inside])
    for i in range(gt.shape[1]):  # re-appearance after a gap of unseen frames
        t = 1
        while t < T:
            if not vis[t, i]:
                g0 = t
                while t < T and not vis[t, i]:
                    t += 1
                gap = t - g0
                if t < T:
                    for lo, hi in GAP_BINS:
                        if lo <= gap < hi:
                            add(f"reappear/gap{lo}-{hi}", err[t : t + 10, i])
            t += 1
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-frames", type=int, default=None)
    args = ap.parse_args()
    total = defaultdict(lambda: [0.0, 0])
    n = 0
    for p in sorted(glob.glob(args.gt)):
        pf = Path(args.pred) / f"{Path(p).stem}.npz"
        if not pf.exists():
            continue
        pr = np.load(pf)
        seq = tapvid_npz.load(p, args.num_frames)
        for k, (se, c) in analyze(seq, pr["traj"].astype(np.float64), pr["query_idx"]).items():
            total[k][0] += se
            total[k][1] += c
        n += 1
    res = {k: {"mean_EPE": se / c if c else float("nan"), "count": c} for k, (se, c) in sorted(total.items())}
    Path(args.out).write_text(json.dumps({"num_sequences": n, "breakdown": res}, indent=1))
    for k, v in res.items():
        print(f"{k:28s} EPE={v['mean_EPE']:.4f} n={v['count']}")


if __name__ == "__main__":
    main()
