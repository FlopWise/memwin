"""Descriptive: how many query tracks per set are hard for interpolation (mean error of ground-truth linear
interpolation from K_ref evenly spaced frames >= 5 / 20 cm), and over how many sequences they spread. GT only.
  python -m ff3d.eval.hard_counts --out <json>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ff3d.data import tapvid_npz
from ff3d.eval.difficulty_strat import interp_err

SETS = {"po_test500": ("T05_uq_uniform64", 500), "po_test1000": ("T05_uq_uniform64", 1000),
        "po_test2000": ("T05_uq_uniform64", 2000), "dr_test300": ("T05_uq_uniform64", 300),
        "adt300": ("T05_uq_uniform64", 300), "pstudio150": ("T05_uq_uniform64", 150),
        "drlate600": ("T04_uq/uniform64", 600)}
GT = {"po_test500": "data/po_long/test_T500", "po_test1000": "data/po_long/test_T1000",
      "po_test2000": "data/po_long/test_T2000", "dr_test300": "data/dr_long/test_T300",
      "adt300": "data/worldtrack/worldtrack_release/adt_mini", "pstudio150": "data/tapvid3d/pstudio",
      "drlate600": "data/dr_long/test_late_T600"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--kref", type=int, nargs="+", default=[32, 64])
    args = ap.parse_args()
    res = {}
    for s, (run, T) in SETS.items():
        res[s] = {}
        errs, per_seq = {K: [] for K in args.kref}, {K: [] for K in args.kref}
        for pf in sorted(Path("runs/test", run, "pred", s).glob("*.npz")):
            seq = tapvid_npz.load(str(Path(GT[s]) / pf.name), T)
            gt = seq.tracks_ref0[:, np.load(pf)["query_idx"]]
            for K in args.kref:
                e = interp_err(gt, K)
                errs[K].append(e)
                per_seq[K].append([int((e >= 0.05).sum()), int((e >= 0.2).sum())])
        for K in args.kref:
            e = np.concatenate(errs[K])
            ps = np.array(per_seq[K])
            res[s][f"K{K}"] = {"tracks": int(np.isfinite(e).sum()), "ge5cm": int((e >= 0.05).sum()),
                               "ge20cm": int((e >= 0.2).sum()), "seqs": int(len(ps)),
                               "seqs_with_20_ge5cm": int((ps[:, 0] >= 20).sum()),
                               "seqs_with_20_ge20cm": int((ps[:, 1] >= 20).sum())}
        print(s, json.dumps(res[s]), flush=True)
    Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
