"""RR8 analysis: how much of the error is the per-window scale? (uses ground truth; an upper bound, not a method)

For each sequence: apply the protocol's single global median-norm scale, then additionally rescale each temporal
segment of `--seg` frames by its own ground-truth-fitted median-norm scale, and recompute APD / EPE. Applied with the
same segmentation to memory windows (where segments = blocks) and to whole-clip encoding (control), so the gain of the
oracle on memory windows beyond that on whole-clip encoding measures scale error that the block registration adds.
Usage: python -m ff3d.eval.oracle_scale --runs runs/test/T01_uq_memwin runs/test/T01_uq_whole --seg 32 \
           --sets po_test1000:data/po_long/test_T1000:1000 ... --out <json>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ff3d.data import tapvid_npz
from ff3d.metrics.track3d import THRESHOLDS_M, apd, median_scale


def evaluate(gt, pred, seg):
    valid = np.isfinite(gt).all(-1) & np.isfinite(pred).all(-1)
    g, p = np.nan_to_num(gt), np.nan_to_num(pred)
    s = median_scale(p, g, valid)
    p = s * p
    err = np.where(valid, np.linalg.norm(p - g, axis=-1), np.nan)
    q = p.copy()
    for t0 in range(0, len(p), seg):
        sl = slice(t0, t0 + seg)
        if valid[sl].any():
            q[sl] *= median_scale(p[sl], g[sl], valid[sl])
    err_o = np.where(valid, np.linalg.norm(q - g, axis=-1), np.nan)
    return (apd(err, THRESHOLDS_M), float(np.nanmean(err)), apd(err_o, THRESHOLDS_M), float(np.nanmean(err_o)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--sets", nargs="+", required=True, help="name:gt_dir:num_frames")
    ap.add_argument("--seg", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = {"seg": args.seg}
    for spec in args.sets:
        name, gdir, T = spec.split(":")
        res[name] = {}
        for run in args.runs:
            pdir = Path(run) / "pred" / name
            rows = []
            for f in sorted(pdir.glob("*.npz")):
                pr = np.load(f)
                seq = tapvid_npz.load(f"{gdir}/{f.stem}.npz", int(T))
                rows.append(evaluate(seq.tracks_ref0[:, pr["query_idx"]], pr["traj"].astype(np.float64), args.seg))
            r = np.array(rows)
            res[name][Path(run).name] = {"n": len(rows), "APD": float(r[:, 0].mean()), "EPE": float(r[:, 1].mean()),
                                         "APD_oracle_seg_scale": float(r[:, 2].mean()),
                                         "EPE_oracle_seg_scale": float(r[:, 3].mean())}
            v = res[name][Path(run).name]
            print(f"{name:12s} {Path(run).name:22s} APD {v['APD']:.3f} -> oracle {v['APD_oracle_seg_scale']:.3f} | "
                  f"EPE {v['EPE']:.3f} -> {v['EPE_oracle_seg_scale']:.3f}", flush=True)
    Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
