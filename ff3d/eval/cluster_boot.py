"""Bootstrap helpers for T29/T30: the clip-level paired bootstrap of the paper (same draws as
ff3d.eval.hard_tracks.bootstrap: 10k, seed 0) with one-sided bounds added, a bootstrap over HOT3D recordings, and
leave-one-participant-out. HOT3D-Long clip names are P<participant>_<sequence>_c<clip>."""
from __future__ import annotations

import numpy as np


def recording(clip: str) -> str:
    return "_".join(clip.split("_")[:2])


def participant(clip: str) -> str:
    return clip.split("_")[0]


def _finite(d: dict) -> dict:
    return {c: float(v) for c, v in d.items() if v is not None and np.isfinite(v)}


def clip_boot(d: dict, n: int = 10000, seed: int = 0) -> dict | None:
    """Paired bootstrap over clips of the per-clip differences `d` (clip -> value), as hard_tracks.bootstrap, plus the
    one-sided 95% bounds (5th and 95th percentiles of the bootstrap means)."""
    d = _finite(d)
    v = np.array(list(d.values()))
    if v.size < 2:
        return None
    m = v[np.random.default_rng(seed).integers(0, v.size, (n, v.size))].mean(1)
    lo, hi, p5, p95 = np.percentile(m, [2.5, 97.5, 5, 95])
    return {"n": int(v.size), "mean_diff": float(v.mean()), "ci95": [float(lo), float(hi)], "lb95_1s": float(p5),
            "ub95_1s": float(p95), "wins": f"{int((v > 0).sum())}/{v.size}"}


def cluster_boot(d: dict, key=recording, n: int = 10000, seed: int = 0) -> dict | None:
    """Bootstrap over clusters (default: HOT3D recordings): draw clusters with replacement and average the differences
    of all clips of the drawn clusters (the point estimate is the clip mean)."""
    d = _finite(d)
    if len(d) < 2:
        return None
    groups = sorted({key(c) for c in d})
    s = np.array([sum(v for c, v in d.items() if key(c) == g) for g in groups])
    k = np.array([sum(1 for c in d if key(c) == g) for g in groups])
    idx = np.random.default_rng(seed).integers(0, len(groups), (n, len(groups)))
    m = s[idx].sum(1) / k[idx].sum(1)
    lo, hi, p5, p95 = np.percentile(m, [2.5, 97.5, 5, 95])
    return {"n": int(k.sum()), "n_clusters": len(groups), "mean_diff": float(s.sum() / k.sum()), "ci95": [float(lo), float(hi)],
            "lb95_1s": float(p5), "ub95_1s": float(p95)}


def excludes_zero(b: dict | None) -> bool | None:
    return None if not b or not b.get("ci95") else bool(b["ci95"][0] > 0 or b["ci95"][1] < 0)


def leave_one_out(d: dict, key=participant) -> dict | None:
    """Clip-level bootstrap with each participant's clips removed: range of means, and in how many cases the
    'interval excludes zero' status differs from the full set."""
    d = _finite(d)
    full = clip_boot(d)
    if not full:
        return None
    cases = {}
    for p in sorted({key(c) for c in d}):
        b = clip_boot({c: v for c, v in d.items() if key(c) != p})
        if b:
            cases[p] = {"mean_diff": b["mean_diff"], "ci95": b["ci95"], "n": b["n"]}
    means = [c["mean_diff"] for c in cases.values()]
    flips = sum(excludes_zero(c) != excludes_zero(full) for c in cases.values())
    return {"n_cases": len(cases), "mean_min": float(min(means)), "mean_max": float(max(means)), "status_changes": int(flips),
            "cases": cases}
