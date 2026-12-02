"""T21 (its pre-registration): uniform-K tracks mapped with the per-frame cameras of the same model's
memory windows, scored in each frame's own camera exactly as T14 (`ff3d.eval.t14.score`).

Scale between the two runs (both in the frame-0 camera, own units): s = median over point-frames finite in both of
|X_windows| / |X_uniform|; hybrid = (s * X_uniform, w2c_pred of the windows run). Paired bootstrap (10k, seed 0):
hybrid - windows, hybrid - uniform; pre-registered checks P-T21a / P-T21b on the set means of the paired differences.
  python -m ff3d.eval.t21 --spec configs/t14_spec.json --out <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ff3d.data import tapvid_npz
from ff3d.eval.hard_tracks import bootstrap
from ff3d.eval.t13 import MARGIN, _mean
from ff3d.eval.t14 import METRICS, score

MODELS = ("UQ", "OD")
PAIR_METRICS = ("delta2d_avg", "apd3d_cam", "apd3d_cam@0.05")


def run_set(name: str, cfg: dict) -> dict:
    per = {f"{m} {k}": {} for m in MODELS for k in ("uniform", "windows", "hybrid")}
    scales = {m: {} for m in MODELS}
    for f in sorted(Path(cfg["gt"]).glob("*.npz")):
        seq = None
        for m in MODELS:
            pu = Path(cfg["runs"][f"{m} uniform"]) / "pred" / name / f.name
            pw = Path(cfg["runs"][f"{m} windows"]) / "pred" / name / f.name
            if not (pu.exists() and pw.exists()):
                continue
            U, W = np.load(pu), np.load(pw)
            assert np.array_equal(U["query_idx"], W["query_idx"]), (name, f.stem, m)
            if seq is None:
                seq = tapvid_npz.load(str(f), cfg["T"], decode_all=False)
            Xu, Xw = U["traj"].astype(np.float64), W["traj"].astype(np.float64)
            ok = np.isfinite(Xu).all(-1) & np.isfinite(Xw).all(-1)
            nu, nw = np.linalg.norm(Xu[ok], axis=-1), np.linalg.norm(Xw[ok], axis=-1)
            s = float(np.median(nw[nu > 0] / nu[nu > 0]))
            scales[m][f.stem] = s
            idx = U["query_idx"]
            per[f"{m} uniform"][f.stem] = score(seq, idx, U)
            per[f"{m} windows"][f.stem] = score(seq, idx, W)
            per[f"{m} hybrid"][f.stem] = score(seq, idx, {"traj": s * Xu, "w2c_pred": W["w2c_pred"]})
    summary = {lab: ({"n": len(d), **{k: _mean([r[k] for r in d.values()]) for k in METRICS}} if d else None)
               for lab, d in per.items()}
    pairs = {}
    for m in MODELS:
        for b in ("windows", "uniform"):
            a_, b_ = f"{m} hybrid", f"{m} {b}"
            seqs = sorted(set(per[a_]) & set(per[b_]))
            pairs[f"{a_} - {b_}"] = {k: bootstrap([per[a_][q][k] - per[b_][q][k] for q in seqs]) for k in PAIR_METRICS}
        seqs = sorted(set(per[f"{m} windows"]) & set(per[f"{m} uniform"]))
        pairs[f"{m} windows - {m} uniform"] = {k: bootstrap([per[f"{m} windows"][q][k] - per[f"{m} uniform"][q][k]
                                                             for q in seqs]) for k in PAIR_METRICS}
    return {"summary": summary, "pairs": pairs, "scale": scales, "per_sequence": per}


def preregistered(res: dict) -> dict:
    md = lambda s, p, k: res[s]["pairs"][p][k]["mean_diff"]   # noqa: E731
    a, b = {}, {}
    for m in MODELS:
        for s in ("adtlong1000", "po_test1000"):
            gap, rec = md(s, f"{m} windows - {m} uniform", "delta2d_avg"), md(s, f"{m} hybrid - {m} uniform", "delta2d_avg")
            a[f"{m} {s}"] = {"gap": gap, "recovered": rec, "holds": rec >= 0.5 * gap}
        for s in res:
            x = md(s, f"{m} hybrid - {m} uniform", "apd3d_cam")
            b[f"{m} {s}"] = {"diff": x, "holds": x >= -MARGIN}
    return {"P-T21a": {"cases": a, "confirmed": all(v["holds"] for v in a.values())},
            "P-T21b": {"cases": b, "confirmed": all(v["holds"] for v in b.values())}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    spec = json.loads(Path(args.spec).read_text())
    res = {}
    for name, cfg in spec.items():
        res[name] = run_set(name, cfg)
        for lab, sm in res[name]["summary"].items():
            if sm:
                print(name, lab, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in sm.items()}, flush=True)
    pre = preregistered(res)
    print(json.dumps(pre, indent=1), flush=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "t21.json").write_text(json.dumps({"sets": res, "preregistered": pre}, indent=1))


if __name__ == "__main__":
    main()
