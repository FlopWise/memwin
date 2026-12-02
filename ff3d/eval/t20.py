"""T20 (its pre-registration): dense predictions sampled at the uniform-K frames and interpolated
(D-sub-K), or filtered by a centred moving average (D-lp), against uniform-K. Saved test predictions only.

Per sequence, after the protocol's global median-norm scale (recomputed per variant): APD, survival, EPE, APD on dynamic
points and on sliding-hard (2 cm) tracks (T13 masks and inclusion rule). Paired bootstrap (10k, seed 0) over sequences;
pre-registered checks P-T20a / P-T20b on the set means of the paired differences.
  python -m ff3d.eval.t20 --spec configs/t20_spec.json --out <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ff3d.data import tapvid_npz
from ff3d.eval.hard_tracks import apd_of, bootstrap
from ff3d.eval.t13 import MARGIN, MIN_TRACKS, _mean, sequence_masks
from ff3d.metrics.track3d import median_scale, survival

K_OF = {"UQ": 64, "OD": 32, "4RC": 128}
DENSE = {"UQ": ("whole", "windows"), "OD": ("windows",), "4RC": ("whole", "windows")}
KEYS = ("APD", "Survival", "EPE", "dyn", "slide2cm")
GAP = 0.02          # P-T20a: survival gap uniform - D that defines a case


def keep_frames(T: int, K: int) -> np.ndarray:
    return np.unique(np.linspace(0, T - 1, K).round().astype(int))


def lp_width(T: int, K: int) -> int:
    """Odd integer nearest to the uniform-K frame spacing (T-1)/(K-1)."""
    return 2 * int(round(((T - 1) / (K - 1) - 1) / 2)) + 1


def sub_interp(traj: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Keep traj at the frames `keep`, interpolate linearly in time (np.interp per track and coordinate, as the
    uniform-K runners); non-finite kept frames are dropped per track; < 2 finite kept frames: track unchanged."""
    T, N, _ = traj.shape
    out = traj.copy()
    fin = np.isfinite(traj[keep]).all(-1)                       # (K, N)
    t = np.arange(T)
    full = fin.all(0)
    if full.any():
        j = np.clip(np.searchsorted(keep, t, side="right") - 1, 0, len(keep) - 2)
        w = ((t - keep[j]) / (keep[j + 1] - keep[j]))[:, None, None]
        a, b = traj[keep[j]][:, full], traj[keep[j + 1]][:, full]
        out[:, full] = (1 - w) * a + w * b
    for i in np.where(~full & (fin.sum(0) >= 2))[0]:
        k = keep[fin[:, i]]
        for c in range(3):
            out[:, i, c] = np.interp(t, k, traj[k, i, c])
    return out


def moving_average(traj: np.ndarray, w: int) -> np.ndarray:
    """Centred moving average over w frames, window truncated at the ends, non-finite values ignored."""
    T = len(traj)
    fin = np.isfinite(traj)
    v = np.where(fin, traj, 0.0)
    cs = np.concatenate([np.zeros((1,) + v.shape[1:]), np.cumsum(v, 0)])
    cn = np.concatenate([np.zeros((1,) + v.shape[1:]), np.cumsum(fin, 0)])
    h = w // 2
    lo, hi = np.clip(np.arange(T) - h, 0, T), np.clip(np.arange(T) + h + 1, 0, T)
    n = cn[hi] - cn[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, (cs[hi] - cs[lo]) / n, np.nan)


def score(gt: np.ndarray, pred: np.ndarray, masks: dict) -> dict:
    valid = np.isfinite(gt).all(-1) & np.isfinite(pred).all(-1)
    sc = median_scale(np.nan_to_num(pred), np.nan_to_num(gt), valid)
    err = np.where(valid, np.linalg.norm(sc * np.nan_to_num(pred) - np.nan_to_num(gt), axis=-1), np.nan)
    r = {"APD": apd_of(err), "Survival": survival(err), "EPE": float(np.nanmean(err))}
    for k in ("dyn", "slide2cm"):
        if masks[k].sum() >= MIN_TRACKS:
            r[k] = apd_of(err[:, masks[k]])
    return r


def run_set(name: str, cfg: dict) -> dict:
    T = cfg["T"]
    per, pairs_def = {}, []
    for m, K in K_OF.items():
        if f"{m} uniform" not in cfg["runs"]:
            continue
        for d in DENSE[m]:
            D = f"{m} {d}"
            if D not in cfg["runs"]:
                continue
            U = f"{m} uniform"
            pairs_def += [(U, D), (U, f"{D} sub"), (U, f"{D} lp"), (f"{D} sub", D), (f"{D} lp", D)]
    for f in sorted(Path(cfg["gt"]).glob("*.npz")):
        seq, q0 = None, None
        for lab, rdir in cfg["runs"].items():
            pf = Path(rdir) / "pred" / name / f.name
            if not pf.exists():
                continue
            pr = np.load(pf)
            if seq is None:
                seq = tapvid_npz.load(str(f), T, decode_all=False)
                q0 = pr["query_idx"]
                gt = seq.tracks_ref0[:, q0].astype(np.float64)
                masks, _ = sequence_masks(gt)
            assert np.array_equal(pr["query_idx"], q0), (name, f.stem, lab)
            traj = pr["traj"].astype(np.float64)
            per.setdefault(lab, {})[f.stem] = score(gt, traj, masks)
            m, kind = lab.split()
            if kind != "uniform":
                K = K_OF[m]
                per.setdefault(f"{lab} sub", {})[f.stem] = score(gt, sub_interp(traj, keep_frames(T, K)), masks)
                per.setdefault(f"{lab} lp", {})[f.stem] = score(gt, moving_average(traj, lp_width(T, K)), masks)
    summary = {lab: {"n": len(d), **{k: _mean([v.get(k) for v in d.values()]) for k in KEYS}} for lab, d in per.items()}
    boots = {}
    for a, b in pairs_def:
        if a not in per or b not in per:
            continue
        common = sorted(set(per[a]) & set(per[b]))
        for k in KEYS:
            boots[f"{a} - {b} / {k}"] = bootstrap([per[a][q][k] - per[b][q][k] for q in common
                                                   if k in per[a][q] and k in per[b][q]])
    return {"T": T, "lp_width": {m: lp_width(T, K) for m, K in K_OF.items()}, "summary": summary,
            "bootstrap": boots, "per_sequence": per}


def preregistered(res: dict) -> dict:
    md = lambda r, p, k: (r["bootstrap"].get(f"{p} / {k}") or {}).get("mean_diff")   # noqa: E731
    cases = []
    for s, r in res.items():
        for m in K_OF:
            for d in DENSE[m]:
                U, D = f"{m} uniform", f"{m} {d}"
                gap, gain = md(r, f"{U} - {D}", "Survival"), md(r, f"{D} sub - {D}", "Survival")
                if gap is not None and gap >= GAP and gain is not None:
                    cases.append({"set": s, "D": D, "gap": gap, "sub_gain": gain, "closes_half": gain >= 0.5 * gap})
    n_close = sum(c["closes_half"] for c in cases)
    a = {"cases": cases, "n_cases": len(cases), "n_closes_half": n_close,
         "confirmed": bool(cases) and 2 * n_close >= len(cases)}
    b = {}
    for m in K_OF:
        fails, checked = [], 0
        for s, r in res.items():
            if r["T"] > 1000:
                continue
            for d in DENSE[m]:
                for v in ("sub", "lp"):
                    x = md(r, f"{m} uniform - {m} {d} {v}", "APD")
                    if x is None:
                        continue
                    checked += 1
                    if x < -MARGIN:
                        fails.append({"set": s, "variant": f"{m} {d} {v}", "diff": x})
        b[m] = {"checked": checked, "failures": fails, "n_failed_sets": len({f["set"] for f in fails})}
    return {"P-T20a": a, "P-T20b": {"per_model": b, "confirmed": all(not v["failures"] for v in b.values()),
                                      "revise_F1_for": [m for m, v in b.items() if v["n_failed_sets"] >= 2]}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    spec = json.loads(Path(args.spec).read_text())
    res = {}
    for name, cfg in spec.items():
        res[name] = run_set(name, cfg)
        for lab, sm in res[name]["summary"].items():
            print(name, lab, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in sm.items()}, flush=True)
    pre = preregistered(res)
    print(json.dumps(pre, indent=1), flush=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "t20.json").write_text(json.dumps({"sets": res, "preregistered": pre}, indent=1))


if __name__ == "__main__":
    main()
