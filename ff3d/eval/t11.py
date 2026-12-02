"""T11 step 2 (its pre-registration): SpatialTrackerV2 reference rows on the test sets.

Per set: clips with a prediction / out of memory (runner log), and on the clips SpatialTrackerV2 completed, per sequence
APD (standard, 0.05 m), APD on dynamic points (path > 1 cm, as T13a) and EPE after the protocol's global median-norm
scale, for SpatialTrackerV2, UniQuery4R uniform-64 and OpenD4RT uniform-32 (same queries); paired bootstrap (10k,
seed 0) SpatialTrackerV2 - each. Descriptive, no prediction.
  python -m ff3d.eval.t11 --root runs/test --out <dir> [--st2-a T22_test_a --st2-b T22_test_b]   (T22)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ff3d.data import tapvid_npz
from ff3d.eval.hard_tracks import apd_of, bootstrap
from ff3d.metrics.track3d import median_scale

SETS = json.loads(Path("configs/t13_spec.json").read_text())   # gt dir and T of the 9 Tab. 1 sets
LONG_B = ("po_test2000", "adtlong1000", "adtlong2000")      # job b of T11 / T22; the other sets ran in job a
# Tab. 1 uniform-K runs of each set (paths relative to the repo; T22 fix: the T11 paths did not cover DR-late-600 and
# ADT-long, where T11 completed no clip)
REFS = {s: {"UQ uniform-64": c["runs"]["UQ uniform"], "OD uniform-32": c["runs"]["OD uniform"]}
        for s, c in json.loads(Path("configs/t20_spec.json").read_text()).items()}
KEYS = ("APD", "APD@0.05", "APD_dyn", "EPE")


def score(gt, pred) -> dict:
    valid = np.isfinite(gt).all(-1) & np.isfinite(pred).all(-1)
    sc = median_scale(np.nan_to_num(pred), np.nan_to_num(gt), valid)
    err = np.where(valid, np.linalg.norm(sc * np.nan_to_num(pred) - np.nan_to_num(gt), axis=-1), np.nan)
    dyn = np.nansum(np.linalg.norm(np.diff(gt, axis=0), axis=-1), axis=0) > 0.01
    return {"APD": apd_of(err), "APD@0.05": apd_of(err, (0.05,)),
            "APD_dyn": apd_of(err[:, dyn]) if dyn.any() else np.nan, "EPE": float(np.nanmean(err))}


def oom_count(root: Path, run: str, T: int, names: set) -> int:
    """Runner log lines {"seq", "T", "oom": true} of this set (matched by sequence name and clip length)."""
    n = set()
    for line in (root / run / "stdout.log").read_text().splitlines():
        if line.startswith("{") and '"oom": true' in line:
            d = json.loads(line)
            if d["T"] == T and d["seq"] in names:
                n.add(d["seq"])
    return len(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--st2-a", default="T11_st2_a")
    ap.add_argument("--st2-b", default="T11_st2_b")
    args = ap.parse_args()
    ST2 = {s: (args.st2_b if s in LONG_B else args.st2_a) for s in SETS}
    root = Path(args.root)
    res = {}
    for s, cfg in SETS.items():
        st = root / ST2[s] / "pred" / s
        files = sorted(st.glob("*.npz")) if st.exists() else []
        refs = REFS[s]
        names = {f.stem for f in Path(cfg["gt"]).glob("*.npz")}
        r = {"n_gt": len(names), "n_pred": len(files), "n_oom": oom_count(root, ST2[s], cfg["T"], names)}
        per = {"SpaTrackerV2": {}, **{k: {} for k in refs}}
        for f in files:
            pr = np.load(f)
            seq = tapvid_npz.load(f"{cfg['gt']}/{f.name}", cfg["T"], decode_all=False)
            gt = seq.tracks_ref0[:, pr["query_idx"]].astype(np.float64)
            per["SpaTrackerV2"][f.stem] = {**score(gt, pr["traj"].astype(np.float64)), "sec": float(pr["seconds"])}
            for lab, run in refs.items():
                rf = Path(run) / "pred" / s / f.name
                if rf.exists():
                    q = np.load(rf)
                    assert np.array_equal(q["query_idx"], pr["query_idx"]), (s, f.stem, lab)
                    per[lab][f.stem] = score(gt, q["traj"].astype(np.float64))
        if files:
            r["summary"] = {lab: {"n": len(d), **{k: float(np.nanmean([v[k] for v in d.values()])) for k in KEYS}}
                            for lab, d in per.items() if d}
            r["summary"]["SpaTrackerV2"]["sec"] = float(np.mean([v["sec"] for v in per["SpaTrackerV2"].values()]))
            r["pairs"] = {}
            for lab in refs:
                common = sorted(set(per["SpaTrackerV2"]) & set(per[lab]))
                r["pairs"][f"SpaTrackerV2 - {lab}"] = {
                    k: bootstrap([(per["SpaTrackerV2"][q][k] - per[lab][q][k]) * (-1 if k == "EPE" else 1)
                                  for q in common]) for k in KEYS}
            r["per_sequence"] = per
        res[s] = r
        print(s, {k: v for k, v in r.items() if k not in ("per_sequence",)}, flush=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "t11.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
