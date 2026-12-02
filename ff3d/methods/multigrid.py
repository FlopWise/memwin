"""T23 (its pre-registration): M interleaved uniform grids, one encoding each, numpy only.

The union U = round(linspace(0, T-1, M(K-1) + 1)) (unique) is split into M grids: grid m = frame 0 + U[1:][m::M], so
every grid holds the query frame and K - 1 frames spread over the whole video. Each grid is encoded once; all grids
predict the tracks in the frame-0 camera, each in its own scale. Grid m is scaled to grid 0 by
s_m = median over queries of |X^0(0)| / |X^m(0)| (frame-0 predictions, finite and > 0); frame 0 comes from grid 0,
every other union frame from the grid that encoded it. M = 1 is uniform-K exactly.
"""

from __future__ import annotations

import numpy as np


def grids(T: int, K: int, M: int) -> list[np.ndarray]:
    if M == 1:
        return [np.unique(np.linspace(0, T - 1, K).round().astype(int))]
    U = np.unique(np.linspace(0, T - 1, M * (K - 1) + 1).round().astype(int))
    out = [np.concatenate([[0], U[1:][m::M]]) for m in range(M)]
    return [g for g in out if len(g) > 1]


def scale_to(ref0: np.ndarray, x0: np.ndarray) -> float:
    """Scale that maps frame-0 predictions x0 (N, 3) onto ref0 (N, 3): median of the norm ratio."""
    a, b = np.linalg.norm(ref0, axis=-1), np.linalg.norm(x0, axis=-1)
    ok = np.isfinite(a) & np.isfinite(b) & (b > 0) & (a > 0)
    return float(np.median(a[ok] / b[ok])) if ok.any() else 1.0


def merge(grid_frames: list[np.ndarray], trajs: list[np.ndarray], c2ws: list[np.ndarray] | None = None):
    """trajs[m]: (len(grid m), N, 3), c2ws[m]: (len(grid m), 4, 4) or None. Returns (frames, traj, c2w or None, scales)
    on the sorted union of the grid frames."""
    scales = [1.0] + [scale_to(trajs[0][0], t[0]) for t in trajs[1:]]
    fr, tr, cw = [grid_frames[0]], [trajs[0]], [c2ws[0]] if c2ws is not None else None
    for m in range(1, len(trajs)):
        fr.append(grid_frames[m][1:])
        tr.append(scales[m] * trajs[m][1:])
        if c2ws is not None:
            c = c2ws[m][1:].copy()
            c[:, :3, 3] *= scales[m]
            cw.append(c)
    frames = np.concatenate(fr)
    order = np.argsort(frames, kind="stable")
    assert len(np.unique(frames)) == len(frames)
    traj = np.concatenate(tr)[order]
    c2w = np.concatenate(cw)[order] if c2ws is not None else None
    return frames[order], traj, c2w, np.asarray(scales)
