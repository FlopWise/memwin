"""T29 (its pre-registration): the 32-frame clip used to predict target frame t from query frame 0, under one
context rule. Every clip is {0, t} plus 30 further frames (31 when t = 0). `official` (the official anchor clip) is built
by the runner from OpenD4RT's own `_make_anchor_clip_indices`; the other rules are defined here.

  spread : the uniform-K frames themselves (one clip for every t; reproduces uniform-K)
  shifted: 30 consecutive frames ending GAP frames before t, [t-GAP-29, t-GAP]; if that leaves frame 1, the 30 frames
           starting GAP frames after t, [t+GAP, t+GAP+29]
  strided: t - STRIDE*j for j = 1..30 that are >= 1; if fewer than 30, then t + STRIDE*j for j = 1, 2, ... until 30
"""
from __future__ import annotations

import numpy as np

GAP, STRIDE, N = 100, 4, 32
RULES = ("official", "spread", "shifted", "strided")


def clip(rule: str, T: int, t: int, keep: np.ndarray, gap: int = GAP, stride: int = STRIDE, n: int = N) -> np.ndarray:
    """Sorted frame indices of the clip for target t (frame 0 is always the first)."""
    m = n - 1 if t == 0 else n - 2
    if rule == "spread":
        c = np.asarray(keep, int)
        assert len(c) == n and c[0] == 0 and t in c, (len(c), t)
        return c
    if rule == "shifted":
        c = np.arange(t - gap - m + 1, t - gap + 1) if t - gap - m + 1 >= 1 else np.arange(t + gap, t + gap + m)
    elif rule == "strided":
        c = [t - stride * j for j in range(1, m + 1) if t - stride * j >= 1]
        j = 1
        while len(c) < m:
            c.append(t + stride * j)
            j += 1
        c = np.asarray(c, int)
    else:
        raise ValueError(rule)
    assert c.min() >= 1 and c.max() <= T - 1, (rule, T, t, c.min(), c.max())
    out = np.unique(np.concatenate([[0, t], c]))
    assert len(out) == n, (rule, T, t, len(out))
    return out


def _selftest():
    from ff3d.eval.t20 import keep_frames
    for T in (500, 1000):
        keep = keep_frames(T, N)
        for rule in ("spread", "shifted", "strided"):
            for t in keep:
                ci = clip(rule, T, int(t), keep)
                assert ci[0] == 0 and int(t) in ci
                if rule == "shifted":
                    rest = np.setdiff1d(ci, [0, t])
                    assert np.all(np.diff(rest) == 1) and np.min(np.abs(rest - t)) >= GAP
                if rule == "strided":
                    rest = np.setdiff1d(ci, [0, t])
                    assert np.all(np.abs(rest - t) % STRIDE == 0) and np.max(np.abs(rest - t)) <= STRIDE * N
    print("context_clips selftest ok")


if __name__ == "__main__":
    _selftest()
