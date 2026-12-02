"""Camera helpers for T14 (its pre-registration), numpy only (used inside every model venv).

Conventions: c2w / w2c are (4, 4) with the frame-0 camera as world, OpenCV axes.
"""

from __future__ import annotations

import numpy as np


def _quat(R):
    """(..., 3, 3) rotation -> (..., 4) unit quaternion (w, x, y, z)."""
    R = np.asarray(R, np.float64)
    w = np.sqrt(np.maximum(0, 1 + R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2])) / 2
    x = np.sqrt(np.maximum(0, 1 + R[..., 0, 0] - R[..., 1, 1] - R[..., 2, 2])) / 2
    y = np.sqrt(np.maximum(0, 1 - R[..., 0, 0] + R[..., 1, 1] - R[..., 2, 2])) / 2
    z = np.sqrt(np.maximum(0, 1 - R[..., 0, 0] - R[..., 1, 1] + R[..., 2, 2])) / 2
    x = np.copysign(x, R[..., 2, 1] - R[..., 1, 2])
    y = np.copysign(y, R[..., 0, 2] - R[..., 2, 0])
    z = np.copysign(z, R[..., 1, 0] - R[..., 0, 1])
    q = np.stack([w, x, y, z], -1)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def _rot(q):
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def _slerp(q0, q1, a):
    d = np.sum(q0 * q1, -1, keepdims=True)
    q1 = np.where(d < 0, -q1, q1)
    d = np.abs(d)
    th = np.arccos(np.clip(d, -1, 1))
    small = th < 1e-6
    s = np.where(small, 1.0, np.sin(th))
    w0 = np.where(small, 1 - a, np.sin((1 - a) * th) / s)
    w1 = np.where(small, a, np.sin(a * th) / s)
    q = w0 * q0 + w1 * q1
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def interp_c2w(c2w_keep: np.ndarray, keep: np.ndarray, T: int) -> np.ndarray:
    """Cameras of all T frames from those of the encoded frames `keep` (sorted): slerp of the rotation, linear
    interpolation of the camera centre between the two neighbouring encoded frames; held outside [keep[0], keep[-1]]."""
    keep = np.asarray(keep)
    t = np.clip(np.arange(T), keep[0], keep[-1])
    j = np.clip(np.searchsorted(keep, t, side="right") - 1, 0, len(keep) - 2) if len(keep) > 1 else np.zeros(T, int)
    if len(keep) == 1:
        return np.repeat(c2w_keep[:1], T, 0)
    a = ((t - keep[j]) / np.maximum(keep[j + 1] - keep[j], 1))[:, None]
    q = _quat(c2w_keep[:, :3, :3])
    out = np.tile(np.eye(4), (T, 1, 1))
    out[:, :3, :3] = _rot(_slerp(q[j], q[j + 1], a))
    out[:, :3, 3] = (1 - a) * c2w_keep[j, :3, 3] + a * c2w_keep[j + 1, :3, 3]
    return out


def rigid_from_points(p_cam: np.ndarray, p_world: np.ndarray):
    """Umeyama Sim(3) p_world ≈ σ R p_cam + t over finite pairs; returns (c2w = [R | t], σ). The camera centre (t) and
    orientation (R) do not depend on σ; σ is returned as a diagnostic (1 for a self-consistent model)."""
    ok = np.isfinite(p_cam).all(-1) & np.isfinite(p_world).all(-1)
    c2w = np.full((4, 4), np.nan)
    if ok.sum() < 3:
        return c2w, float("nan")
    src, dst = p_cam[ok].astype(np.float64), p_world[ok].astype(np.float64)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    sig = float(np.trace(np.diag(D) @ S) / xs.var(0).sum())
    c2w = np.eye(4)
    c2w[:3, :3], c2w[:3, 3] = R, mu_d - sig * R @ mu_s
    return c2w, sig


def grid_uv(n: int = 32) -> np.ndarray:
    """n × n pixel-centre grid in normalised [0, 1] image coordinates, (n², 2) as (u, v)."""
    g = (np.arange(n) + 0.5) / n
    u, v = np.meshgrid(g, g)
    return np.stack([u.ravel(), v.ravel()], -1).astype(np.float32)
