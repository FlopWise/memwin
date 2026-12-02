"""Synthetic check of tools/eval_long_tracks.py: a burst the reference misses, a perfect and an interpolating prediction."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("elt", Path(__file__).resolve().parents[1] / "tools" / "eval_long_tracks.py")
elt = importlib.util.module_from_spec(spec); spec.loader.exec_module(elt)


def clip(tmp):
    T, N = 321, 60
    gt = np.zeros((T, N, 3)); gt[..., 2] = 2.0; gt[..., 0] = np.linspace(-.5, .5, N)
    gt[150:165, :30, 1] = np.hanning(15)[:, None] * 0.6                        # short excursion of half of the tracks
    np.savez(tmp / "c.npz", tracks_XYZ=gt, visibility=np.ones((T, N), bool))
    return np.load(tmp / "c.npz"), gt


def test_perfect_and_interpolating(tmp_path):
    z, gt = clip(tmp_path)
    np.savez(tmp_path / "p.npz", traj=gt)
    r = elt.clip_metrics(z, np.load(tmp_path / "p.npz"), 32)
    assert r["apd"] == 1.0 and r["bi"] == 1.0 and r["burst"] == 1.0 and r["strong"] == 1.0
    np.savez(tmp_path / "q.npz", traj=elt.interp(gt, 32))
    r = elt.clip_metrics(z, np.load(tmp_path / "q.npz"), 32)
    assert r["apd"] > 0.97                      # standard metric hardly notices
    assert r["burst"] < r["apd"] - 0.15         # the burst does
    assert r["hard"] is None                    # the track average dilutes it (no hard track)
    assert r["bi"] == 0.0                       # by definition: it is the reference
