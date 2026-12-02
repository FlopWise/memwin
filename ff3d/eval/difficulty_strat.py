"""T07-A: APD per interpolation-difficulty bin. A track's difficulty = mean over frames of the error of ground-truth
linear interpolation from the K frames of uniform-K (K given per model). Point-frames are pooled per bin over the
sequences of a set, after each sequence's protocol scale (computed on all points of that sequence).
  python -m ff3d.eval.difficulty_strat --spec <json> --out <json>
spec: {"<set>": {"gt": dir, "T": int, "models": {"UQ": {"K": 64, "runs": {"uniform": dir, "windows": dir, ...}}, ...}}}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ff3d.data import tapvid_npz
from ff3d.metrics.track3d import THRESHOLDS_M, median_scale

BINS = [(0.0, 0.01), (0.01, 0.05), (0.05, 0.2), (0.2, np.inf)]
NAMES = ["<1cm", "1-5cm", "5-20cm", ">=20cm"]


def interp_err(gt, K):
    T = len(gt)
    keep = np.unique(np.linspace(0, T - 1, K).round().astype(int))
    valid = np.isfinite(gt).all(-1)
    out = np.full(gt.shape[1], np.nan)
    for i in range(gt.shape[1]):
        ok = valid[keep, i]
        if ok.sum() < 2:
            continue
        o = np.stack([np.interp(np.arange(T), keep[ok], gt[keep[ok], i, c]) for c in range(3)], -1)
        e = np.linalg.norm(o - gt[:, i], axis=-1)[valid[:, i]]
        out[i] = e.mean() if e.size else np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    spec = json.loads(Path(args.spec).read_text())
    res = {}
    for s, cfg in spec.items():
        res[s] = {}
        for model, mcfg in cfg["models"].items():
            hits = {lab: [[0.0, 0] for _ in BINS] for lab in mcfg["runs"]}  # per bin: (sum of within-threshold, count)
            ntracks = [0] * len(BINS)
            for f in sorted(Path(cfg["gt"]).glob("*.npz")):
                seq = None
                for lab, run in mcfg["runs"].items():
                    pf = Path(run) / "pred" / s / f"{f.stem}.npz"
                    if not pf.exists():
                        continue
                    if seq is None:
                        seq = tapvid_npz.load(str(f), cfg["T"])
                        pr0 = np.load(pf)
                        gt = seq.tracks_ref0[:, pr0["query_idx"]]
                        diff = interp_err(gt, mcfg["K"])
                        bin_of = np.full(len(diff), -1)
                        for b, (lo, hi) in enumerate(BINS):
                            bin_of[(diff >= lo) & (diff < hi)] = b
                        for b in range(len(BINS)):
                            ntracks[b] += int((bin_of == b).sum())
                    pr = np.load(pf)
                    assert np.array_equal(pr["query_idx"], pr0["query_idx"]), (s, f.stem, lab)
                    pred = pr["traj"].astype(np.float64)
                    valid = np.isfinite(gt).all(-1) & np.isfinite(pred).all(-1)
                    sc = median_scale(np.nan_to_num(pred), np.nan_to_num(gt), valid)
                    err = np.where(valid, np.linalg.norm(sc * np.nan_to_num(pred) - np.nan_to_num(gt), axis=-1), np.nan)
                    for b in range(len(BINS)):
                        e = err[:, bin_of == b]
                        e = e[np.isfinite(e)]
                        if e.size:
                            hits[lab][b][0] += float(np.mean([(e < t).mean() for t in THRESHOLDS_M])) * e.size
                            hits[lab][b][1] += int(e.size)
            res[s][model] = {"K": mcfg["K"], "n_tracks": dict(zip(NAMES, ntracks)),
                             "APD": {lab: {NAMES[b]: (h[b][0] / h[b][1] if h[b][1] else None) for b in range(len(BINS))}
                                     for lab, h in hits.items()}}
            print(s, model, "tracks per bin", ntracks, flush=True)
            for lab, v in res[s][model]["APD"].items():
                print("   ", f"{lab:10s}", {k: (round(x, 3) if x is not None else None) for k, x in v.items()}, flush=True)
    Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
