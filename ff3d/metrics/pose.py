"""Camera trajectory metrics: ATE and RPE after Umeyama alignment (evo-style definitions)."""

from __future__ import annotations

import numpy as np


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True):
    """Least-squares (s, R, t) minimising |dst - (s R src + t)|^2. src, dst: (N, 3)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = float(np.trace(np.diag(D) @ S) / xs.var(0).sum()) if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def ate(pred_c2w: np.ndarray, gt_c2w: np.ndarray, with_scale: bool = True) -> float:
    """RMSE of camera centres after Sim(3) (or SE(3)) alignment. Inputs (T, 4, 4) camera-to-world."""
    s, R, t = umeyama(pred_c2w[:, :3, 3], gt_c2w[:, :3, 3], with_scale)
    aligned = (s * (R @ pred_c2w[:, :3, 3].T)).T + t
    return float(np.sqrt(np.mean(np.sum((aligned - gt_c2w[:, :3, 3]) ** 2, axis=1))))


def rpe(pred_c2w: np.ndarray, gt_c2w: np.ndarray, with_scale: bool = True, delta: int = 1):
    """Mean translational (scaled to gt units) and rotational (degrees) relative pose error."""
    s, _, _ = umeyama(pred_c2w[:, :3, 3], gt_c2w[:, :3, 3], with_scale)
    pred = pred_c2w.copy()
    pred[:, :3, 3] *= s
    et, er = [], []
    for i in range(len(pred) - delta):
        rel_p = np.linalg.inv(pred[i]) @ pred[i + delta]
        rel_g = np.linalg.inv(gt_c2w[i]) @ gt_c2w[i + delta]
        e = np.linalg.inv(rel_g) @ rel_p
        et.append(np.linalg.norm(e[:3, 3]))
        cos = np.clip((np.trace(e[:3, :3]) - 1) / 2, -1.0, 1.0)
        er.append(np.degrees(np.arccos(cos)))
    return float(np.mean(et)), float(np.mean(er))
