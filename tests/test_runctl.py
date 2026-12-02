import numpy as np
import pytest

from ff3d.utils import runctl


def test_atomic_save_and_done(tmp_path):
    p = tmp_path / "x.npz"
    assert not runctl.done(p)
    runctl.save_npz_atomic(p, a=np.arange(3))
    assert runctl.done(p) and np.load(p)["a"].tolist() == [0, 1, 2]
    assert not list(tmp_path.glob("*.tmp.npz"))


def test_pause_flag(tmp_path, monkeypatch):
    flag = tmp_path / "PAUSE"
    monkeypatch.setenv("FF3D_PAUSE_FILE", str(flag))
    runctl.check_pause()  # no flag: returns
    flag.touch()
    with pytest.raises(SystemExit) as e:
        runctl.check_pause("test")
    assert e.value.code == runctl.EXIT_PAUSED
