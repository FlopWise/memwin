"""T09: hard-track protocol (its pre-registration) on saved test predictions; CPU only.

Hard tracks: mean error of ground-truth linear interpolation from K_ref = 32 evenly spaced frames >= 5 cm (primary)
or >= 20 cm. APD_hard over their point-frames after each sequence's protocol scale; beyond-interpolation score BI =
among point-frames where that interpolation fails at threshold d, the fraction a method gets within d (mean over the
standard thresholds with >= 100 such point-frames). Per-sequence values, set means, pooled values, paired bootstrap.
  python -m ff3d.eval.hard_tracks --spec configs/t09_hard_spec.json --out <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ff3d.data import tapvid_npz
from ff3d.metrics.track3d import THRESHOLDS_M, median_scale

K_REF = 32
HARD = {"ge5cm": 0.05, "ge20cm": 0.20}
MIN_HARD_TRACKS = 20
MIN_BI_POINTS = 100
PAIRS = [("UQ windows", "UQ uniform"), ("UQ whole", "UQ uniform"), ("OD windows", "OD uniform"),
         ("OD anchor", "OD uniform"), ("4RC windows", "4RC uniform"), ("4RC whole", "4RC uniform")]


def oracle(gt: np.ndarray, K: int = K_REF):
    """Linear interpolation of gt (T, N, 3) from K evenly spaced frames; NaN for tracks missing at a kept frame."""
    T = len(gt)
    keep = np.unique(np.linspace(0, T - 1, K).round().astype(int))
    j = np.clip(np.searchsorted(keep, np.arange(T), side="right") - 1, 0, len(keep) - 2)
    w = (np.arange(T) - keep[j]) / (keep[j + 1] - keep[j])
    out = (1 - w)[:, None, None] * gt[keep[j]] + w[:, None, None] * gt[keep[j + 1]]
    out[:, ~np.isfinite(gt[keep]).all((0, 2))] = np.nan
    return out


def apd_of(err, ths=THRESHOLDS_M):
    e = err[np.isfinite(err)]
    return float(np.mean([(e < t).mean() for t in ths])) if e.size else float("nan")


def bi_of(err, oerr, ths=THRESHOLDS_M):
    vals = []
    for t in ths:
        m = np.isfinite(err) & np.isfinite(oerr) & (oerr >= t)
        if m.sum() >= MIN_BI_POINTS:
            vals.append(float((err[m] < t).mean()))
    return (float(np.mean(vals)) if vals else float("nan")), int(len(vals))


def bootstrap(d, n=10000, seed=0):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if d.size < 2:
        return {"n": int(d.size), "mean_diff": float(d.mean()) if d.size else None, "ci95": None, "wins": None}
    idx = np.random.default_rng(seed).integers(0, d.size, (n, d.size))
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    return {"n": int(d.size), "mean_diff": float(d.mean()), "ci95": [float(lo), float(hi)],
            "wins": f"{int((d > 0).sum())}/{d.size}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    spec = json.loads(Path(args.spec).read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for s, cfg in spec.items():
        per = {lab: {} for lab in cfg["runs"]}
        pooled = {lab: {k: [] for k in ("hard5", "hard20", "bi_e", "bi_o")} for lab in cfg["runs"]}
        counts = {}
        for f in sorted(Path(cfg["gt"]).glob("*.npz")):
            seq = None
            for lab, run in cfg["runs"].items():
                pf = Path(run) / "pred" / s / f"{f.stem}.npz"
                if not pf.exists():
                    continue
                pr = np.load(pf)
                if seq is None:
                    seq = tapvid_npz.load(str(f), cfg["T"])
                    q0 = pr["query_idx"]
                    gt = seq.tracks_ref0[:, q0]
                    orc = oracle(gt)
                    oerr = np.linalg.norm(orc - gt, axis=-1)                          # (T, N)
                    d = np.nanmean(np.where(np.isfinite(gt).all(-1), oerr, np.nan), axis=0)
                    hard5, hard20 = d >= HARD["ge5cm"], d >= HARD["ge20cm"]
                    counts[f.stem] = {"tracks": int(np.isfinite(d).sum()), "ge5cm": int(hard5.sum()),
                                      "ge20cm": int(hard20.sum())}
                assert np.array_equal(pr["query_idx"], q0), (s, f.stem, lab)
                pred = pr["traj"].astype(np.float64)
                valid = np.isfinite(gt).all(-1) & np.isfinite(pred).all(-1)
                sc = median_scale(np.nan_to_num(pred), np.nan_to_num(gt), valid)
                err = np.where(valid, np.linalg.norm(sc * np.nan_to_num(pred) - np.nan_to_num(gt), axis=-1), np.nan)
                r = {"apd_all": apd_of(err)}
                for key, h in (("ge5cm", hard5), ("ge20cm", hard20)):
                    if h.sum() >= MIN_HARD_TRACKS:
                        r[f"apd_hard_{key}"] = apd_of(err[:, h])
                        r[f"apd_hard_{key}@0.05"] = apd_of(err[:, h], (0.05,))
                r["bi"], r["bi_thresholds"] = bi_of(err, oerr)
                r["bi@0.05"], _ = bi_of(err, oerr, (0.05,))
                per[lab][f.stem] = r
                pooled[lab]["hard5"].append(err[:, hard5].ravel())
                pooled[lab]["hard20"].append(err[:, hard20].ravel())
                pooled[lab]["bi_e"].append(err.ravel())
                pooled[lab]["bi_o"].append(oerr.ravel())
        summ = {}
        for lab, seqs in per.items():
            if not seqs:
                continue
            m = lambda k: float(np.nanmean([v.get(k, np.nan) for v in seqs.values()])) if any(k in v for v in seqs.values()) else None
            p = pooled[lab]
            e5, e20 = np.concatenate(p["hard5"]), np.concatenate(p["hard20"])
            summ[lab] = {"n_seqs": len(seqs), "apd_all": m("apd_all"), "apd_hard_ge5cm": m("apd_hard_ge5cm"),
                         "apd_hard_ge5cm@0.05": m("apd_hard_ge5cm@0.05"), "apd_hard_ge20cm": m("apd_hard_ge20cm"),
                         "bi": m("bi"), "bi@0.05": m("bi@0.05"),
                         "pooled_apd_hard_ge5cm": apd_of(e5), "pooled_apd_hard_ge20cm": apd_of(e20),
                         "pooled_bi": bi_of(np.concatenate(p["bi_e"]), np.concatenate(p["bi_o"]))[0]}
        boots = {}
        for a, b in PAIRS:
            if a not in per or b not in per or not per[a] or not per[b]:
                continue
            for k in ("apd_hard_ge5cm", "apd_hard_ge20cm", "bi"):
                common = sorted(set(per[a]) & set(per[b]))
                diffs = [per[a][q].get(k, np.nan) - per[b][q].get(k, np.nan) for q in common]
                boots[f"{a} - {b} / {k}"] = bootstrap(diffs)
        res[s] = {"counts": counts, "summary": summ, "bootstrap": boots, "per_sequence": per}
        print(f"== {s}: hard tracks {sum(c['ge5cm'] for c in counts.values())} (>=5cm), "
              f"{sum(c['ge20cm'] for c in counts.values())} (>=20cm)", flush=True)
        for lab, v in summ.items():
            print(f"   {lab:22s}", {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v.items()}, flush=True)
        for k, v in boots.items():
            print(f"   {k:40s}", v, flush=True)
    (out / "hard_tracks.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
