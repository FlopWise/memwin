"""Geometry checks for ff3d.data.adt_tracks (synthetic scenes; no ADT data needed)."""

import numpy as np
import pytest

from ff3d.data import adt_tracks as at

F, CX, CY, N = 280.0, 256.0, 256.0, 512


def rand_pose(rng, scale=1.0):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, rng.normal(size=3) * scale
    return T


def test_rot_image_matches_pil():
    Image = pytest.importorskip("PIL.Image")
    a = np.random.default_rng(0).integers(0, 255, (8, 8, 3), dtype=np.uint8)
    assert np.array_equal(at.rot_image(a), np.array(Image.fromarray(a).rotate(-90)))


def test_pixel_and_camera_rotation_agree():
    rng = np.random.default_rng(1)
    X = np.c_[rng.uniform(-1, 1, (50, 2)), rng.uniform(1, 3, 50)]
    uv, _ = at.project(X, F, CX, CY)
    fx, fy, cxr, cyr = at.rotated_intrinsics(F, CX, CY, N)
    Xr = at.to_rotated(X)
    uvr = np.c_[fx * Xr[:, 0] / Xr[:, 2] + cxr, fy * Xr[:, 1] / Xr[:, 2] + cyr]
    assert np.allclose(at.pix_unrot_to_rot(uv, N), uvr)
    assert np.allclose(at.pix_rot_to_unrot(uvr, N), uv)
    # the image rotation moves pixel contents the same way
    img = np.zeros((N, N), int)
    img[10, 300] = 1                          # unrotated pixel (x=300, y=10)
    y_r, x_r = np.argwhere(at.rot_image(img))[0]
    assert np.allclose(at.pix_unrot_to_rot(np.array([300.0, 10.0]), N), [x_r, y_r])


@pytest.mark.parametrize("ray", [False, True])
def test_backproject_roundtrip(ray):
    rng = np.random.default_rng(2)
    X = np.c_[rng.uniform(-1, 1, (20, 2)), rng.uniform(1, 3, 20)]
    uv, z = at.project(X, F, CX, CY)
    d = np.linalg.norm(X, axis=1) if ray else z
    assert np.allclose(at.backproject(uv, d, F, CX, CY, ray_depth=ray), X)


def synthetic_cache(rng, T=30):
    Tc = np.stack([rand_pose(rng, 0.2) for _ in range(T)])
    obj0 = rand_pose(rng)
    move = [np.eye(4) for _ in range(T)]
    for t in range(T):
        move[t][:3, 3] = [0.01 * t, 0.0, 0.005 * t]
    To = np.stack([m @ obj0 for m in move])[None]                     # one dynamic object
    return at.Cache(T_scene_cam=Tc, obj_ids=np.array([7]), T_scene_obj=To,
                    inst_ids=np.array([3, 7, 9]), inst_ok=np.array([True, True, False]),
                    inst_dynamic=np.array([False, True, False]), f=F, cx=CX, cy=CY, n=N)


def test_trajectories_static_and_dynamic():
    rng = np.random.default_rng(3)
    c = synthetic_cache(rng)
    T = len(c.T_scene_cam)
    tq = np.array([0, 5, 12])
    Xc = np.c_[rng.uniform(-0.5, 0.5, (3, 2)), rng.uniform(1, 3, 3)]  # in front of the camera at t_q
    Xs = np.stack([at.apply(c.T_scene_cam[t], Xc[i:i + 1])[0] for i, t in enumerate(tq)])
    uv, z = at.project(Xc, F, CX, CY)
    out, usable = at.trajectories(c, uv, z, np.array([3, 7, 9]), tq)
    assert usable.tolist() == [True, True, False]
    w2c = np.linalg.inv(c.T_scene_cam)
    # static: the scene point stays put
    assert np.allclose(out[:, 0], at.apply(w2c, np.repeat(Xs[:1], T, 0)))
    # dynamic: rigidly attached to object 7
    Xo = at.apply(np.linalg.inv(c.T_scene_obj[0, tq[1]]), Xs[1:2])[0]
    exp = at.apply(c.T_scene_obj[0], np.repeat(Xo[None], T, 0))
    assert np.allclose(out[:, 1], at.apply(w2c, exp))
    assert np.allclose(out[tq[1], 1], Xc[1])
    assert np.isnan(out[:, 2]).all()


def test_visibility_depth_test_and_person_mask():
    c = synthetic_cache(np.random.default_rng(4), T=2)
    X = np.array([[[0.0, 0.0, 2.0], [0.0, 0.0, 3.0], [5.0, 0.0, 1.0]]] * 2)    # on surface, behind it, outside image
    depth = np.full((2, N, N), 2.0)
    vis = at.visibility(c, X, depth, delta=0.05)
    assert vis[0].tolist() == [True, False, False]
    person = np.zeros((2, N, N), bool)
    person[1, 256, 256] = True
    assert at.visibility(c, X, depth, 0.05, person)[:, 0].tolist() == [True, False]


def test_flicker_filter():
    vis = np.zeros((20, 2), bool)
    vis[::2, 1] = True                                                  # 19 changes
    vis[:5, 0] = True                                                   # 1 change
    assert at.flicker_ok(vis).tolist() == [True, False]
