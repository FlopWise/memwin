"""T17 (its pre-registration): motion-adaptive choice of the K encoded frames, numpy only.

Pass 1 encodes K1 = round(rho K) evenly spaced frames; per coarse segment j (between consecutive pass-1 frames) the
motion m_j is a statistic (mean or 90th percentile) over queries of the predicted 3D displacement between its two ends.
The remaining K - K1 frames go to the segments in proportion to m_j (largest remainder); a segment of g frames can take
at most g - 1 new ones, the excess is re-allocated the same way among segments with room. New frames are evenly spaced
inside their segment.
"""

from __future__ import annotations

import numpy as np


def uniform_frames(T: int, K: int) -> np.ndarray:
    return np.unique(np.linspace(0, T - 1, K).round().astype(int))


def parse(spec: str) -> tuple[float, str]:
    """'0.5:mean' -> (0.5, 'mean'); stat in {mean, p90}."""
    rho, stat = spec.split(":")
    assert stat in ("mean", "p90"), stat
    return float(rho), stat


def _largest_remainder(w: np.ndarray, n: int, cap: np.ndarray) -> np.ndarray:
    alloc = np.zeros(len(w), int)
    w = np.where(np.isfinite(w), np.maximum(w, 0), 0).astype(float)
    while n > 0:
        room = alloc < cap
        if not room.any():
            break
        ww = np.where(room, w, 0)
        if ww.sum() <= 0:
            ww = room.astype(float)          # no motion signal left: spread evenly over the segments with room
        q = ww / ww.sum() * n
        add = np.minimum(np.floor(q).astype(int), cap - alloc)
        left = n - add.sum()
        rem = np.where(room & (alloc + add < cap), q - np.floor(q), -1)
        for j in np.argsort(-rem, kind="stable")[:left]:
            if rem[j] >= 0:
                add[j] += 1
        if add.sum() == 0:
            break
        alloc += add
        n -= add.sum()
    return alloc


def adaptive_frames(T: int, K: int, rho: float, stat: str, traj1: np.ndarray, keep1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """traj1: (K1, N, 3) pass-1 tracks at frames keep1. Returns (the K frames, per-segment motion m_j)."""
    disp = np.linalg.norm(traj1[1:] - traj1[:-1], axis=-1)                 # (K1 - 1, N)
    m = (np.nanmean(disp, 1) if stat == "mean" else np.nanpercentile(disp, 90, axis=1))
    gaps = np.diff(keep1)
    alloc = _largest_remainder(m, K - len(keep1), gaps - 1)
    new = [np.round(np.linspace(keep1[j], keep1[j + 1], a + 2)[1:-1]).astype(int) for j, a in enumerate(alloc) if a > 0]
    frames = np.unique(np.concatenate([keep1] + new)) if new else keep1
    return frames, m
