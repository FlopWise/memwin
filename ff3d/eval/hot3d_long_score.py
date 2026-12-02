"""Score 3D point-track predictions on HOT3D-Long with the metrics of the paper (the code path of ff3d.eval.t25).

  python -m ff3d.eval.hot3d_long_score --gt 'data/hot3d/T1000/*.npz' --T 1000 --pred <dir> --out metrics.json

<dir>/<clip>.npz must hold `traj` (T, N, 3), the tracks in the camera of frame 0 at any scale (one global median-norm
scale per clip is fitted, as in the protocol), and `query_idx` (N,), the indices of the queried tracks in the clip
(`query_indices.json` of the release lists the indices used in the paper). Metrics per clip and their means: APD over all
point-frames (`all`), on tracks moving >= 10 cm (`strong`), on burst point-frames (`burst`: 32-frame ground-truth
interpolation misses them by >= 5 cm; a clip counts with >= 100 of them), the beyond-interpolation score (`BI_K32`),
survival and EPE.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from ff3d.data import tapvid_npz
from ff3d.eval.t13 import _mean, sequence_masks
from ff3d.eval.t26 import metrics

KEYS = ("all", "strong", "burst", "BI_K32", "Survival", "all_EPE")


def score(gt_glob: str, T: int, pred_dir: str) -> dict:
    per = {}
    for f in sorted(glob.glob(gt_glob)):
        p = Path(pred_dir) / Path(f).name
        if not p.exists():
            continue
        P = np.load(p)
        seq = tapvid_npz.load(f, T, decode_all=False)
        gt = seq.tracks_ref0[:, P["query_idx"]].astype(np.float64)
        masks, oerr = sequence_masks(gt)
        per[Path(f).stem] = metrics(gt, P["traj"].astype(np.float64), masks, oerr)
    return {"n": len(per), "summary": {k: _mean([v.get(k) for v in per.values()]) for k in KEYS}, "per_clip": per}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--T", type=int, required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    r = score(a.gt, a.T, a.pred)
    print(json.dumps({"n": r["n"], **r["summary"]}))
    Path(a.out).write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
