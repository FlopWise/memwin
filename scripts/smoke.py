"""CPU smoke test: the metric code on synthetic tracks, end to end in a few seconds (no GPU, no data, no weights)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ff3d.metrics.track3d import track_metrics  # noqa: E402


def main() -> None:
    rng = np.random.default_rng(0)
    T, N = 40, 200
    gt = np.cumsum(rng.normal(scale=0.01, size=(T, N, 3)), axis=0) + np.array([0, 0, 2.0])
    valid = np.ones((T, N), dtype=bool)
    perfect = track_metrics(gt.copy(), gt, valid)
    noisy = track_metrics(gt + rng.normal(scale=0.05, size=gt.shape), gt, valid)
    assert perfect["APD"] == 1.0 and perfect["EPE"] < 1e-9, perfect
    assert 0.0 < noisy["APD"] < perfect["APD"], (noisy, perfect)
    print(f"smoke ok: perfect APD={perfect['APD']:.3f}, noisy APD={noisy['APD']:.3f}")


if __name__ == "__main__":
    main()
