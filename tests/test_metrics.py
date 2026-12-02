import numpy as np

from ff3d.metrics.depth import depth_metrics
from ff3d.metrics.pose import ate, rpe, umeyama
from ff3d.metrics.track3d import apd, epe, survival, track_metrics


def _rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == "z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def test_track_perfect_up_to_scale():
    rng = np.random.default_rng(0)
    gt = rng.normal(size=(20, 50, 3)) + [0, 0, 5]
    valid = np.ones((20, 50), bool)
    m = track_metrics(gt / 3.0, gt, valid)
    assert abs(m["scale"] - 3.0) < 1e-6
    assert m["EPE"] < 1e-9 and m["APD"] == 1.0 and m["Survival"] == 1.0


def test_survival_first_failure():
    err = np.zeros((10, 2))
    err[4, 0] = 2.0  # point 0 fails at frame index 4 for every threshold
    s = survival(err, thresholds=(1.0,))
    assert abs(s - np.mean([4 / 10, 1.0])) < 1e-9


def test_apd_ignores_invalid():
    err = epe(np.zeros((2, 2, 3)), np.array([[[0.2, 0, 0]] * 2] * 2), np.array([[True, False], [True, False]]))
    assert apd(err, thresholds=(0.1, 0.3)) == 0.5


def test_umeyama_recovers_sim3():
    rng = np.random.default_rng(1)
    src = rng.normal(size=(100, 3))
    R = _rot("z", 30) @ _rot("y", 10)
    dst = 2.5 * src @ R.T + [1, 2, 3]
    s, R2, t = umeyama(src, dst)
    assert abs(s - 2.5) < 1e-6 and np.allclose(R2, R, atol=1e-6) and np.allclose(t, [1, 2, 3], atol=1e-6)


def test_ate_rpe_zero_for_scaled_trajectory():
    T = 15
    poses = np.tile(np.eye(4), (T, 1, 1))
    for i in range(T):
        poses[i, :3, :3] = _rot("z", 3 * i)
        poses[i, :3, 3] = [0.1 * i, np.sin(i / 3), 0.05 * i]
    pred = poses.copy()
    pred[:, :3, 3] *= 0.5
    assert ate(pred, poses) < 1e-9
    t, r = rpe(pred, poses)
    assert t < 1e-9 and r < 1e-5


def test_depth_scale_invariance():
    rng = np.random.default_rng(2)
    gt = rng.uniform(1, 10, size=(4, 8, 8))
    valid = np.ones_like(gt, bool)
    m = depth_metrics(gt * 0.3, gt, valid, mode="median")
    assert m["AbsRel"] < 1e-9 and m["delta1.25"] == 1.0
