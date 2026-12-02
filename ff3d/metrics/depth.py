"""Video depth metrics with per-sequence alignment (MonST3R/CUT3R-style protocol)."""

from __future__ import annotations

import numpy as np


def align(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray, mode: str) -> np.ndarray:
    """Align a whole sequence of depth maps with one scale (or scale+shift) fitted on valid pixels."""
    p, g = pred[valid], gt[valid]
    if mode == "median":
        return pred * (np.median(g) / np.median(p))
    if mode == "scale_shift":
        A = np.stack([p, np.ones_like(p)], 1)
        (s, b), *_ = np.linalg.lstsq(A, g, rcond=None)
        return pred * s + b
    if mode == "none":
        return pred
    raise ValueError(mode)


def depth_metrics(pred, gt, valid, mode: str = "median", max_depth: float | None = None) -> dict:
    if max_depth is not None:
        valid = valid & (gt < max_depth)
    valid = valid & (gt > 0)
    a = align(pred, gt, valid, mode)
    p, g = np.clip(a[valid], 1e-6, None), gt[valid]
    ratio = np.maximum(p / g, g / p)
    return {"AbsRel": float(np.mean(np.abs(p - g) / g)), "delta1.25": float(np.mean(ratio < 1.25))}
