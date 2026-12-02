"""T28 (its pre-registration): official modes vs. uniform-K on burst point-frames, by distance to uniform-K's
encoded frames, and with the official prediction resampled at those frames.
  python -m ff3d.eval.t28 --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ff3d.data import tapvid_npz
from ff3d.eval.hard_tracks import bootstrap
from ff3d.eval.t13 import sequence_masks
from ff3d.eval.t20 import keep_frames, sub_interp
from ff3d.eval.t25 import RUNS, SETS
from ff3d.metrics.track3d import THRESHOLDS_M, median_scale

PAIRS = {"OD": ("OD anchor", "OD uniform", 32), "P4D": ("P4D official", "P4D uniform48", 48),
         "UQ win": ("UQ windows", "UQ uniform", 64), "OD win": ("OD windows", "OD uniform", 32)}
PRIMARY = ("OD", "P4D")
MIN_PF = 100


def burst_apd(gt, pred, sel):
    """APD on the point-frames `sel` after the protocol's global median-norm scale (computed on all valid point-frames)."""
    valid = np.isfinite(gt).all(-1) & np.isfinite(pred).all(-1)
    sc = median_scale(np.nan_to_num(pred), np.nan_to_num(gt), valid)
    err = np.linalg.norm(sc * np.nan_to_num(pred) - np.nan_to_num(gt), axis=-1)
    b = sel & valid
    return float(np.mean([(err[b] < t).mean() for t in THRESHOLDS_M])) if b.sum() >= MIN_PF else None


def run_set(name, gt_dir, T):
    per = {}
    for f in sorted(Path(gt_dir).glob("*.npz")):
        preds = {lab: Path("runs/test") / r / "pred" / name / f.name for lab, r in RUNS.items()}
        need = {x for p in PAIRS.values() for x in p[:2]}
        if not all(preds[x].exists() for x in need if x in preds):
            continue
        seq, q0, out = None, None, {}
        for key, (o, u, K) in PAIRS.items():
            Po, Pu = np.load(preds[o]), np.load(preds[u])
            if seq is None:
                seq = tapvid_npz.load(str(f), T, decode_all=False)
                q0 = Pu["query_idx"]
                gt = seq.tracks_ref0[:, q0].astype(np.float64)
                _, oerr = sequence_masks(gt)
                burst = np.nan_to_num(oerr[32]) >= 0.05
            assert np.array_equal(Po["query_idx"], q0) and np.array_equal(Pu["query_idx"], q0)
            keep = keep_frames(T, K)
            d = np.min(np.abs(np.arange(T)[:, None] - keep[None, :]), axis=1) / ((T - 1) / (K - 1))
            near, far = (d <= 0.25)[:, None] & burst, (d > 0.25)[:, None] & burst
            xo, xu = Po["traj"].astype(np.float64), Pu["traj"].astype(np.float64)
            xr = sub_interp(xo, keep)
            out[key] = {"off_near": burst_apd(gt, xo, near), "uni_near": burst_apd(gt, xu, near),
                        "off_far": burst_apd(gt, xo, far), "uni_far": burst_apd(gt, xu, far),
                        "off": burst_apd(gt, xo, burst), "uni": burst_apd(gt, xu, burst), "res": burst_apd(gt, xr, burst),
                        "n_near": int((near & np.isfinite(gt).all(-1)).sum()), "n_far": int((far & np.isfinite(gt).all(-1)).sum())}
        per[f.stem] = out
    return per


def diff(per, key, fn):
    v = []
    for c in per.values():
        x = c.get(key)
        if x is None:
            continue
        try:
            v.append(fn(x))
        except TypeError:          # a bin below MIN_PF
            pass
    return bootstrap(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    res = {}
    for name, (g, T) in SETS.items():
        per = run_set(name, g, T)
        s = {}
        for key in PAIRS:
            s[key] = {
                "adv_near": diff(per, key, lambda x: x["off_near"] - x["uni_near"]),
                "adv_far": diff(per, key, lambda x: x["off_far"] - x["uni_far"]),
                "far_minus_near": diff(per, key, lambda x: (x["off_far"] - x["uni_far"]) - (x["off_near"] - x["uni_near"])),
                "adv": diff(per, key, lambda x: x["off"] - x["uni"]),
                "resample_loss": diff(per, key, lambda x: x["off"] - x["res"]),
                "resampled_minus_uniform": diff(per, key, lambda x: x["res"] - x["uni"])}
        res[name] = {"summary": s, "per_clip": per}
        for key, v in s.items():
            print(name, key, {k: (round(b["mean_diff"], 4) if b and b.get("mean_diff") is not None else None,
                                  [round(c, 4) for c in b["ci95"]] if b and b.get("ci95") else None) for k, b in v.items()}, flush=True)
    S = res["hot3d1000"]["summary"]
    m = lambda b: b["mean_diff"] if b and b.get("mean_diff") is not None else None   # noqa: E731
    a = {k: {"far_minus_near": m(S[k]["far_minus_near"]), "holds": (m(S[k]["far_minus_near"]) or -1) >= 0.03} for k in PRIMARY}
    b = {k: {"resample_loss": m(S[k]["resample_loss"]), "half_adv": 0.5 * (m(S[k]["adv"]) or 0),
             "holds": m(S[k]["resample_loss"]) is not None and m(S[k]["resample_loss"]) >= 0.5 * (m(S[k]["adv"]) or 0)}
         for k in PRIMARY}
    res["preregistered"] = {"P-T28a": {"cases": a, "confirmed": all(v["holds"] for v in a.values())},
                            "P-T28b": {"cases": b, "confirmed": all(v["holds"] for v in b.values())}}
    print(json.dumps(res["preregistered"]), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "t28.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
