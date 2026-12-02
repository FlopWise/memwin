"""E05 diagnostic: visible-vs-occluded separation among in-image rows (GT state 0 vs 1).

For each (rows glob, head) pair: AUROC of the head's P(visible), and of every raw feature in its better direction
(including log_zratio / surf_conf when present). Also the overall visible-vs-not AUROC for reference.
Usage: python -m ff3d.eval.occlusion_diag --set E02:'data/e02/valB_T1000_mem8/*.npz':runs/.../head.pt \
           --set E05:'data/e05/valB_T1000_mem8/*.npz':runs/.../head.pt --out <json>
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from ff3d.eval.score_uncertainty import auroc
from ff3d.methods.vis_unc_head import load_head, load_rows, predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", required=True, help="name:rows_glob:head_path")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = {}
    for spec in args.set:
        name, rows, head = spec.split(":")
        X, S, _, _ = load_rows(rows)
        names = json.loads((Path(sorted(glob.glob(rows))[0]).parent / "FEAT_NAMES.json").read_text())
        m, mu, sd = load_head(head)
        P, _ = predict(m, mu, sd, X)
        inimg = S < 2
        vis = S == 0
        raw = {}
        for j, n in enumerate(names):
            a = auroc(X[inimg, j], vis[inimg])
            raw[n] = max(a, 1 - a)
        res[name] = {"n_inimage": int(inimg.sum()), "frac_occluded_inimage": float((S[inimg] == 1).mean()),
                     "head_AUROC_vis_vs_occ_inimage": auroc(P[inimg, 0], vis[inimg]),
                     "head_AUROC_visible_all": auroc(P[:, 0], vis),
                     "raw_AUROC_vis_vs_occ_inimage": dict(sorted(raw.items(), key=lambda kv: -kv[1]))}
        print(name, json.dumps({k: v for k, v in res[name].items() if k != "raw_AUROC_vis_vs_occ_inimage"}),
              "top raw:", list(res[name]["raw_AUROC_vis_vs_occ_inimage"].items())[:4], flush=True)
    Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
