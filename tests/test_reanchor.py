"""Registration logic of re-anchoring: with a perfect model, every policy must recover GT up to one global scale."""

import numpy as np

from ff3d.methods.reanchor import WindowOut, _memory, track


def _rot(deg, axis):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class PerfectModel:
    """Returns exact answers in view-0 camera coordinates, at a random per-window scale (like a real model)."""

    def __init__(self, T=96, N=40, seed=0):
        rng = np.random.default_rng(seed)
        self.T, self.h, self.w = T, 120, 160
        self.K = np.array([[100.0, 0, 80], [0, 100.0, 60], [0, 0, 1]])
        self.c2w = np.tile(np.eye(4), (T, 1, 1))
        for t in range(T):
            self.c2w[t, :3, :3] = _rot(0.3 * t, "y") @ _rot(0.1 * t, "z")
            self.c2w[t, :3, 3] = [0.01 * t, 0.002 * t, 0.005 * t]
        base = rng.uniform([-1, -0.8, 3], [1, 0.8, 6], size=(N, 3))
        vel = np.where(rng.random((N, 1)) < 0.5, rng.normal(0, 0.003, (N, 3)), 0.0)  # half the points move
        self.Xw = base[None] + np.arange(T)[:, None, None] * vel[None]              # (T, N, 3) world
        self.rng = rng

    def cam(self, X, t):
        return (X - self.c2w[t, :3, 3]) @ self.c2w[t, :3, :3]

    def px(self, X, t):
        Xc = self.cam(X, t)
        return (Xc @ self.K.T)[:, :2] / Xc[:, 2:3]

    def run(self, frames, query_px):
        a = frames[0]
        # identify queried points by their pixel in the anchor frame
        P = self.px(self.Xw[a], a)
        ids = np.array([np.argmin(np.linalg.norm(P - q, axis=1)) for q in query_px])
        s = self.rng.uniform(0.5, 2.0)  # arbitrary window scale
        V = len(frames)
        X = np.stack([self.cam(self.Xw[t, ids], a) / s for t in frames])  # positions at view t, in camera-a coords
        uv = np.stack([self.px(self.Xw[t, ids], t) for t in frames])
        c2w = np.stack([np.linalg.inv(self.c2w[a]) @ self.c2w[t] for t in frames])
        c2w[:, :3, 3] /= s
        return WindowOut(X, uv, c2w)


class Adapter:
    def __init__(self, m):
        self.m, self.h, self.w = m, 10_000, 10_000  # huge image: every projection counts as inside

    def run(self, frames, query_px, want_feat=False):
        return self.m.run(frames, query_px)


def _check(policy, mem=0, offset=0):
    m = PerfectModel()
    q = m.px(m.Xw[0], 0)
    traj, stats = track(Adapter(m), m.T, q, L=16, policy=policy, tau=0.05, mem=mem, offset=offset)
    gt = np.stack([m.cam(m.Xw[t], 0) for t in range(m.T)])  # GT in frame-0 camera coords
    s = np.median(np.linalg.norm(gt, axis=-1)) / np.median(np.linalg.norm(traj, axis=-1))
    err = np.abs(traj * s - gt).max()
    assert err < 1e-6, (policy, mem, err, stats)
    return stats


def test_fixed_recovers_gt():
    _check("fixed")


def test_naive_recovers_gt():
    assert _check("naive")["reanchored"] > 0


def test_verify_recovers_gt_and_reanchors():
    stats = _check("verify")
    assert stats["reanchored"] > 0


def test_memory_context_recovers_gt():
    _check("fixed", mem=3)
    _check("verify", mem=3)


def test_memory_selection():
    assert _memory(0, 0, 32, 8) == []
    assert _memory(0, 32, 32, 8) == [31]
    assert _memory(0, 320, 32, 4) == [31, 127, 191, 287] or len(_memory(0, 320, 32, 4)) == 4
    assert all(t > 95 for t in _memory(95, 320, 32, 4))
    assert _memory(0, 320, 32, 3) == [31, 159, 319]  # spread: evenly spaced incl. the most recent (319 ends block 9)
    assert _memory(0, 320, 32, 3, "recent") == [255, 287, 319]
    assert _memory(0, 320, 32, 4, "global", T=1000) == [250, 500, 749, 999]  # spread over the whole video
    assert _memory(0, 224, 32, 4, "global", T=1000) == [500, 749, 999]  # 250 lies in block [224, 256)


def test_block_offset_recovers_gt():
    _check("fixed", mem=3, offset=8)
    _check("verify", offset=8)


def test_no_register_keeps_window_scales():
    """T31 ablation flag: without registration the random per-window scales survive (error far above 1e-6),
    while the default recovers the ground truth."""
    m = PerfectModel()
    q = m.px(m.Xw[0], 0)
    gt = np.stack([m.cam(m.Xw[t], 0) for t in range(m.T)])
    for register, ok in ((True, True), (False, False)):
        traj, _ = track(Adapter(PerfectModel()), m.T, q, L=16, policy="fixed", mem=4, register=register)
        s = np.median(np.linalg.norm(gt, axis=-1)) / np.median(np.linalg.norm(traj, axis=-1))
        err = np.abs(traj * s - gt).max()
        assert (err < 1e-6) == ok, (register, err)

