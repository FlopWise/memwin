"""Ground-truth 3D tracks for Aria Digital Twin clips (T08), from a render cache; numpy only.

Geometry follows TAPVid-3D's ADT pipeline (paper Eq. 1-3): a query pixel is back-projected with the ground-truth
depth, attached to its instance (the 6DoF pose of a dynamic object; the scene frame for static instances) and moved
with the instance pose and the camera pose. The stored images are the linear-camera renders rotated by -90 degrees
(PIL `rotate(-90)` = clockwise); depth and segmentation stay in the unrotated linear camera. For a square image of
side N, an unrotated pixel (x, y) maps to (N-1-y, x) and an unrotated camera point (X, Y, Z) to (-Y, X, Z).

Cache (written by scripts/data/make_adt_long.py render): see `load_cache`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# unrotated linear camera -> camera of the image rotated by -90 degrees (clockwise)
ROT = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def rot_image(a: np.ndarray) -> np.ndarray:
    """Clockwise 90-degree rotation of an (H, W, ...) array, identical to PIL Image.rotate(-90) for square images."""
    return np.ascontiguousarray(np.rot90(a, k=-1))


def rotated_intrinsics(f: float, cx: float, cy: float, n: int) -> np.ndarray:
    """fx, fy, cx, cy of the rotated image (pixel centres at integers, as in projectaria's linear camera)."""
    return np.array([f, f, (n - 1) - cy, cx])


def pix_rot_to_unrot(xy_rot: np.ndarray, n: int) -> np.ndarray:
    """Rotated-image pixel (x', y') -> unrotated pixel (x, y) = (y', N-1-x')."""
    return np.stack([xy_rot[..., 1], (n - 1) - xy_rot[..., 0]], -1)


def pix_unrot_to_rot(xy: np.ndarray, n: int) -> np.ndarray:
    return np.stack([(n - 1) - xy[..., 1], xy[..., 0]], -1)


def backproject(xy: np.ndarray, depth: np.ndarray, f: float, cx: float, cy: float, ray_depth: bool = False):
    """Unrotated pixels (M, 2) with depth (M,) in metres -> unrotated camera points (M, 3).
    ray_depth: depth is the distance along the ray instead of the z coordinate."""
    d = np.stack([(xy[:, 0] - cx) / f, (xy[:, 1] - cy) / f, np.ones(len(xy))], -1)
    if ray_depth:
        d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    return d * depth[:, None]


def project(X: np.ndarray, f: float, cx: float, cy: float):
    """Unrotated camera points (..., 3) -> pixels (..., 2) and z (...)."""
    z = X[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = np.stack([f * X[..., 0] / z + cx, f * X[..., 1] / z + cy], -1)
    return uv, z


def apply(T: np.ndarray, X: np.ndarray) -> np.ndarray:
    """4x4 transform(s) applied to points: T (4, 4) or (M, 4, 4), X (M, 3)."""
    if T.ndim == 2:
        return X @ T[:3, :3].T + T[:3, 3]
    return np.einsum("mij,mj->mi", T[:, :3, :3], X) + T[:, :3, 3]


@dataclass
class Cache:
    T_scene_cam: np.ndarray      # (T, 4, 4) unrotated camera -> scene
    obj_ids: np.ndarray          # (O,) dynamic instance ids with poses
    T_scene_obj: np.ndarray      # (O, T, 4, 4) object -> scene (NaN where missing)
    inst_ids: np.ndarray         # (I,) all instance ids
    inst_ok: np.ndarray          # (I,) usable as a query: OBJECT and RIGID
    inst_dynamic: np.ndarray     # (I,) motion type DYNAMIC
    f: float
    cx: float
    cy: float
    n: int                       # image side (square)


def trajectories(c: Cache, xy_unrot: np.ndarray, depth_q: np.ndarray, inst_q: np.ndarray, t_q: np.ndarray,
                 ray_depth: bool = False):
    """Tracks of queries given as unrotated pixels at frames t_q, with their depth (m) and instance id.
    Returns (T, M, 3) points in the unrotated camera of every frame (NaN where the instance has no pose) and a mask
    (M,) of queries whose instance is usable."""
    Xc = backproject(xy_unrot, depth_q, c.f, c.cx, c.cy, ray_depth)                    # camera at t_q
    out, usable = trajectories_from_points(c, Xc, inst_q, t_q)
    usable &= depth_q > 0
    out[:, ~usable] = np.nan
    return out, usable


def trajectories_from_points(c: Cache, Xc: np.ndarray, inst_q: np.ndarray, t_q: np.ndarray):
    """As `trajectories`, from points (M, 3) given in the unrotated camera of their query frames."""
    T, M = len(c.T_scene_cam), len(Xc)
    Xs = apply(c.T_scene_cam[t_q], Xc)                                                # scene at t_q
    row = {int(i): k for k, i in enumerate(c.inst_ids)}
    k = np.array([row.get(int(i), -1) for i in inst_q], int)
    usable = k >= 0
    usable[usable] &= c.inst_ok[k[usable]]
    dyn = np.zeros(M, bool)
    dyn[usable] = c.inst_dynamic[k[usable]]
    orow = {int(i): j for j, i in enumerate(c.obj_ids)}
    o = np.array([orow.get(int(i), -1) for i in inst_q], int)
    usable &= ~dyn | (o >= 0)
    S = np.repeat(Xs[None], T, 0)                                                     # static: fixed in the scene
    for m in np.nonzero(usable & dyn)[0]:
        P = c.T_scene_obj[o[m]]                                                       # (T, 4, 4)
        Xo = apply(np.linalg.inv(P[t_q[m]]), Xs[m:m + 1])[0]                          # object frame (TAPVid-3D Eq. 2)
        S[:, m] = np.einsum("tij,j->ti", P[:, :3, :3], Xo) + P[:, :3, 3]              # Eq. 3
    w2c = np.linalg.inv(c.T_scene_cam)
    out = np.einsum("tij,tmj->tmi", w2c[:, :3, :3], S) + w2c[:, None, :3, 3]
    out[:, ~usable] = np.nan
    return out, usable


def visibility(c: Cache, X: np.ndarray, depth: np.ndarray, delta: float, person: np.ndarray | None = None):
    """X (T, M, 3) unrotated camera points, depth (T, N, N) metres (0 = invalid), person (T, N, N) bool or None.
    Visible: in the image, z > 0, |z - depth| < delta at the nearest pixel, not on a person mask."""
    uv, z = project(X, c.f, c.cx, c.cy)
    ui, vi = np.rint(uv[..., 0]), np.rint(uv[..., 1])
    inside = np.isfinite(z) & (z > 1e-6) & (ui >= 0) & (ui <= c.n - 1) & (vi >= 0) & (vi <= c.n - 1)
    ui = np.where(inside, ui, 0).astype(int)
    vi = np.where(inside, vi, 0).astype(int)
    t = np.arange(len(X))[:, None]
    d = depth[t, vi, ui]
    vis = inside & (d > 0) & (np.abs(z - d) < delta)
    if person is not None:
        vis &= ~person[t, vi, ui]
    return vis


def flicker_ok(vis: np.ndarray, frac: float = 0.1) -> np.ndarray:
    """TAPVid-3D's filter: keep tracks whose visibility changes state at most frac * T times."""
    return np.abs(np.diff(vis.astype(np.int8), axis=0)).sum(0) <= frac * len(vis)


def to_rotated(X: np.ndarray) -> np.ndarray:
    return X @ ROT.T


def w2c_rotated(T_scene_cam: np.ndarray) -> np.ndarray:
    R4 = np.eye(4)
    R4[:3, :3] = ROT
    return R4 @ np.linalg.inv(T_scene_cam)
