"""Run control shared by all runners: atomic outputs, skip-existing resume, and a cooperative pause flag.

- `save_npz_atomic(path, **arrays)`: write to a temp file in the same directory, then rename, so a killed job never
  leaves a truncated output that a resumed job would skip.
- `done(path)`: True if an output already exists (resume = re-run the same command; finished items are skipped).
- `check_pause()`: if the pause flag exists (`$FF3D_PAUSE_FILE`, default <repo>/runs/PAUSE) the job exits with
  EXIT_PAUSED after the current item. scripts/pause.sh creates the flag; scripts/resume.sh removes it and relaunches.
- `cap_gpu_memory()`: if `$FF3D_GPU_MEM_CAP_MIB` is set (the GPU cluster, scripts/env.sh), limit PyTorch's allocator on GPU 0
  to that many MiB, so a run on a larger GPU OOMs where it would on the pre-registered GH200 (97871 MiB).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

EXIT_PAUSED = 75  # EX_TEMPFAIL
ROOT = Path(__file__).resolve().parents[2]


def pause_file() -> Path:
    return Path(os.environ.get("FF3D_PAUSE_FILE", ROOT / "runs" / "PAUSE"))


def check_pause(what: str = "") -> None:
    if pause_file().exists():
        print(f"[runctl] pause flag found ({pause_file()}); stopping cleanly {what}", flush=True)
        sys.exit(EXIT_PAUSED)


def done(path: str | Path) -> bool:
    return Path(path).exists()


def save_npz_atomic(path: str | Path, compressed: bool = True, **arrays) -> None:
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp.npz")  # per process: two workers may meet on one item
    (np.savez_compressed if compressed else np.savez)(tmp, **arrays)
    os.replace(tmp, path)


def cap_gpu_memory() -> None:
    cap = os.environ.get("FF3D_GPU_MEM_CAP_MIB")
    if not cap:
        return
    import torch

    total = torch.cuda.get_device_properties(0).total_memory
    frac = min(1.0, int(cap) * 2**20 / total)
    torch.cuda.set_per_process_memory_fraction(frac, 0)
    print(f"[runctl] GPU memory capped at {cap} MiB of {total // 2**20} MiB (fraction {frac:.4f})", flush=True)
