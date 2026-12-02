"""T31 post-hoc diagnostic (validation only, written after the T31 results; not a pre-registered test).

With policy "fixed" every window contains frame 0, so the spread and no-registration runs differ only by the scale
factor s_j of each window (Eq. 2). Per frame, r_t = median over points of |X_spread| / |X_noreg| recovers the s_j of
the window that predicted frame t. Its spread over the video measures how far a model's per-window scales drift,
i.e. what registration has to undo.

Usage (via scripts/launch.sh): python scripts/repro/t31_scales.py --root runs/test --set val1000
(writes scales_<set>.json into $FF3D_RUN_DIR unless --out is given)
"""

import argparse
import glob
import json
import os

import numpy as np


def frame_ratios(a, b):
    na, nb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    ok = np.isfinite(na) & np.isfinite(nb) & (nb > 1e-9)
    r = np.full(a.shape[0], np.nan)
    for t in range(a.shape[0]):
        if ok[t].any():
            r[t] = np.median(na[t][ok[t]] / nb[t][ok[t]])
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/test")
    ap.add_argument("--set", default="val1000")
    ap.add_argument("--runs", nargs="+", default=["T31_uq", "T31_od", "T31_arc"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    args.out = args.out or os.path.join(os.environ["FF3D_RUN_DIR"], f"scales_{args.set}.json")
    out = {"note": "post hoc, validation only; r_t = median |X_spread|/|X_noreg| per frame", "set": args.set}
    for run in args.runs:
        files = sorted(glob.glob(os.path.join(args.root, run, "spread", "pred", args.set, "*.npz")))
        if not files:
            continue
        per = {}
        for f in files:
            g = os.path.join(args.root, run, "noreg", "pred", args.set, os.path.basename(f))
            if not os.path.exists(g):
                continue
            a, b = np.load(f), np.load(g)
            assert np.array_equal(a["query_idx"], b["query_idx"]), f
            lr = np.log(frame_ratios(a["traj"], b["traj"]))
            lr = lr[np.isfinite(lr)]
            lr = lr - lr[0]  # window 0 has s = 1 in both runs
            per[os.path.basename(f)[:-4]] = {
                "std_log_s": float(lr.std()),
                "max_abs_log_s": float(np.abs(lr).max()),
                "frac_frames_off_10pct": float((np.abs(lr) > np.log(1.1)).mean()),
                "s_p05_p95": [float(np.exp(np.percentile(lr, 5))), float(np.exp(np.percentile(lr, 95)))],
            }
        keys = ["std_log_s", "max_abs_log_s", "frac_frames_off_10pct"]
        out[run] = {
            "n_seq": len(per),
            "median_over_seq": {k: float(np.median([v[k] for v in per.values()])) for k in keys},
            "per_sequence": per,
        }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    for run in args.runs:
        if run in out:
            print(run, out[run]["n_seq"], {k: round(v, 3) for k, v in out[run]["median_over_seq"].items()})


if __name__ == "__main__":
    main()
