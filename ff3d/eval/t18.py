"""T18 (its pre-registration): density at a fixed span (part 1) and span at a fixed frame count (part 2).

Per sequence, after the protocol's single global median-norm scale: APD at the standard thresholds and at 0.05 m, on
all and on dynamic points (ground-truth path > 1 cm, as T06), and EPE. Pairs are differences per sequence, paired
bootstrap over sequences (10k resamples, seed 0).
  Q1 (part 1, WorldTrack-64, 64 frames): densest - K=32 per model (UniQuery4R whole clip = K 64; OpenD4RT official
     windows, all 64 frames; Point4D K 48 and chunk-and-chain), per set and pooled over the 200 clips; consecutive K
     pairs for the curve.
  Q2 (part 2, first S frames of PO-1000 / ADT-long-1000, K = 32): uniform-32 - whole clip / memory windows at each S,
     and each strategy's change from S = 64 to S (same sequences).
  python -m ff3d.eval.t18 --root runs/test --out <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ff3d.data import tapvid_npz
from ff3d.eval.fine_metrics import apd_sets
from ff3d.eval.hard_tracks import bootstrap
from ff3d.metrics.track3d import median_scale

WT = "data/worldtrack/worldtrack_release"
P1_SETS = ["adt_mini", "po_mini", "pstudio_mini", "ds_mini"]
P1 = {"UQ": {"K8": "T18_uq/uniform8", "K16": "T18_uq/uniform16", "K32": "T18_uq/uniform32", "K64 (whole)": "T18_uq/whole"},
      "OD": {"K8": "T18_od/uniform8", "K16": "T18_od/uniform16", "K32": "T18_od/uniform32", "official": "T18_od/official"},
      "P4D": {"K8": "T18_p4d/uniform8", "K16": "T18_p4d/uniform16", "K32": "T18_p4d/uniform32", "K48": "T18_p4d/uniform48",
              "chunk": "T18_p4d/chunk"}}
Q1_DENSE = {"UQ": ["K64 (whole)"], "OD": ["official"], "P4D": ["K48", "chunk"]}
SPANS = [64, 128, 256, 512, 1000]
P2_SETS = {"po1000": "data/po_long/test_T1000", "adtlong1000": "data/adt_long/T1000"}
P2 = {"UQ": {"uniform32": "T18_uq/uniform32", "memwin": "T18_uq/memwin", "whole": None},
      "OD": {"uniform32": "T18_od/uniform32", "memwin": "T18_od/memwin"}}
KEYS = ("all@std", "all@0.05", "dyn@std", "dyn@0.05", "epe")
PAIR_KEYS = ("all@std", "all@0.05", "dyn@std")


def p2_run(model, lab, S):
    if model == "UQ" and lab == "whole":
        return "T18_uq/whole" if S <= 128 else "T18_uq_whole/whole"
    return P2[model][lab]


def score(seq, pr) -> dict:
    gt = seq.tracks_ref0[:, pr["query_idx"]].astype(np.float64)
    dyn = np.nansum(np.linalg.norm(np.diff(gt, axis=0), axis=-1), axis=0) > 0.01
    pred = pr["traj"].astype(np.float64)
    valid = np.isfinite(gt).all(-1) & np.isfinite(pred).all(-1)
    sc = median_scale(np.nan_to_num(pred), np.nan_to_num(gt), valid)
    err = np.where(valid, np.linalg.norm(sc * np.nan_to_num(pred) - np.nan_to_num(gt), axis=-1), np.nan)
    return {**apd_sets(err, dyn), "epe": float(np.nanmean(err)), "n_dyn": int(dyn.sum())}


def score_set(root: Path, name: str, gdir: str, T: int, runs: dict) -> dict:
    """{label: {seq: metrics}} for every run that has predictions of `name`."""
    per = {lab: {} for lab in runs}
    for f in sorted(Path(gdir).glob("*.npz")):
        seq = None
        for lab, run in runs.items():
            if run is None or not (pf := root / run / "pred" / name / f.name).exists():
                continue
            if seq is None:
                seq = tapvid_npz.load(str(f), T)
            per[lab][f.stem] = score(seq, np.load(pf))
    return per


def summary(per: dict, root: Path, runs: dict, name: str) -> dict:
    out = {}
    for lab, d in per.items():
        if not d:
            out[lab] = None
            continue
        m = {k: float(np.nanmean([r[k] for r in d.values()])) for k in KEYS}
        mf = root / runs[lab] / f"metrics_{name}.json"
        sm = json.loads(mf.read_text())["summary"] if mf.exists() else {}
        out[lab] = {"n": len(d), **m, "sec": sm.get("mean_seconds"), "peak_gib": sm.get("max_peak_mem_gb")}
    return out


def pair(a: dict, b: dict) -> dict:
    """a - b per common sequence, bootstrap per key."""
    seqs = sorted(set(a) & set(b))
    return {k: bootstrap([a[q][k] - b[q][k] for q in seqs]) for k in PAIR_KEYS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/test")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = Path(args.root)
    res = {"part1": {}, "part2": {}}
    # part 1
    for model, runs in P1.items():
        pooled = {lab: {} for lab in runs}
        res["part1"][model] = {"sets": {}}
        for s in P1_SETS:
            per = score_set(root, s, f"{WT}/{s}", 64, runs)
            for lab in runs:
                pooled[lab].update({f"{s}/{q}": v for q, v in per[lab].items()})
            labs = list(runs)
            res["part1"][model]["sets"][s] = {
                "summary": summary(per, root, runs, s),
                "q1": {f"{d} - K32": pair(per[d], per["K32"]) for d in Q1_DENSE[model]},
                "steps": {f"{labs[i + 1]} - {labs[i]}": pair(per[labs[i + 1]], per[labs[i]]) for i in range(len(labs) - 1)}}
            print("part1", model, s, {lab: (v["n"], round(v["all@std"], 3)) if v else None
                                      for lab, v in res["part1"][model]["sets"][s]["summary"].items()}, flush=True)
        res["part1"][model]["pooled"] = {
            "summary": {lab: ({"n": len(d), **{k: float(np.nanmean([r[k] for r in d.values()])) for k in KEYS}}
                              if d else None) for lab, d in pooled.items()},
            "q1": {f"{d} - K32": pair(pooled[d], pooled["K32"]) for d in Q1_DENSE[model]}}
        for p, b in res["part1"][model]["pooled"]["q1"].items():
            print("Q1", model, p, {k: (round(v["mean_diff"], 4), [round(x, 4) for x in v["ci95"]]) for k, v in b.items()},
                  flush=True)
    # part 2
    for n, gdir in P2_SETS.items():
        res["part2"][n] = {}
        for model, labs in P2.items():
            per_S = {}
            for S in SPANS:
                name = f"{n}_S{S}"
                runs = {lab: p2_run(model, lab, S) for lab in labs}
                per_S[S] = score_set(root, name, gdir, S, runs)
                res["part2"][n].setdefault(model, {})[S] = {
                    "summary": summary(per_S[S], root, runs, name),
                    "pairs": {f"uniform32 - {lab}": pair(per_S[S]["uniform32"], per_S[S][lab]) for lab in labs
                              if lab != "uniform32" and per_S[S][lab]}}
                print("part2", n, model, S, {lab: (v["n"], round(v["all@std"], 3)) if v else None
                                             for lab, v in res["part2"][n][model][S]["summary"].items()}, flush=True)
            res["part2"][n][model]["change_from_S64"] = {
                lab: {S: pair(per_S[S][lab], per_S[64][lab]) for S in SPANS[1:] if per_S[S][lab] and per_S[64][lab]}
                for lab in labs}
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "t18.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
