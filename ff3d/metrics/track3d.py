"""3D point-tracking metrics used by the long-video 4D protocol (Point4D Sec. 4.1 / App. A).

Conventions: trajectories are (T, N, 3) arrays in one shared frame (frame-0 camera for
Point4D-style evaluation), `valid` is (T, N) bool marking where ground truth exists.
Units are metres, so the APD/survival thresholds are absolute after scale alignment.
"""

from __future__ import annotations

import numpy as np

THRESHOLDS_M = (0.1, 0.3, 0.5, 1.0)


def median_scale(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray, mode: str = "norm_ratio") -> float:
    """Single global scale s so that s * pred best matches gt.

    norm_ratio:  median(|gt|) / median(|pred|) over valid points (Point4D: "median-scale alignment").
    point_ratio: median over valid points of |gt| / |pred| (alternative reading; reported as sensitivity).
    """
    g = np.linalg.norm(gt[valid], axis=-1)
    p = np.linalg.norm(pred[valid], axis=-1)
    keep = p > 1e-8
    if not keep.any():
        return 1.0
    if mode == "norm_ratio":
        return float(np.median(g[keep]) / np.median(p[keep]))
    if mode == "point_ratio":
        return float(np.median(g[keep] / p[keep]))
    raise ValueError(mode)


def epe(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Per-(t, i) end-point error; NaN where invalid."""
    err = np.linalg.norm(pred - gt, axis=-1)
    return np.where(valid, err, np.nan)


def apd(err: np.ndarray, thresholds=THRESHOLDS_M) -> float:
    """Mean over thresholds of the fraction of valid (t, i) with error below the threshold."""
    e = err[~np.isnan(err)]
    if e.size == 0:
        return float("nan")
    return float(np.mean([(e < d).mean() for d in thresholds]))


def survival(err: np.ndarray, thresholds=THRESHOLDS_M) -> float:
    """PointOdyssey survival: mean fraction of the video before a track first exceeds the threshold.

    Point4D Eq. 6: (t_fail - 1) / T with t_fail the first failing frame (1-indexed); a track that never
    fails survives the whole video (fraction 1). Invalid frames neither fail nor reset the track.
    Averaged over points, then over thresholds.
    """
    T, N = err.shape
    out = []
    for d in thresholds:
        failed = np.nan_to_num(err, nan=0.0) > d  # (T, N)
        first = np.where(failed.any(0), failed.argmax(0), T)  # 0-indexed first failure, T if none
        out.append(np.mean(first / T))
    return float(np.mean(out))


def track_metrics(pred, gt, valid, scale_mode: str = "norm_ratio", thresholds=THRESHOLDS_M) -> dict:
    s = median_scale(pred, gt, valid, scale_mode)
    err = epe(s * pred, gt, valid)
    return {
        "EPE": float(np.nanmean(err)),
        "APD": apd(err, thresholds),
        "Survival": survival(err, thresholds),
        "scale": s,
        "n_points": int(valid.any(0).sum()),
        "n_valid": int(valid.sum()),
    }
