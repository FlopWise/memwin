"""T15 (its pre-registration): how much of Point4D chunk-and-chain's gap to uniform-48 is per-chunk scale,
per-chunk rigid alignment, and the query hand-over. Ground truth used as oracle (upper bounds, not methods).

Chunk segments: Point4D's chunks start every stride = chunk - overlap frames (40); the runner blends the 8 overlap
frames with weight ell / 7 on the later chunk, so frame g is assigned to the chunk with the larger weight:
clip((g - overlap / 2) // stride, 0, n_chunks - 1).
  (a) per-segment median-norm scale on top of the protocol's global scale (as ff3d.eval.oracle_scale);
  (b) per-segment Umeyama Sim(3) from the predicted to the ground-truth point-frames of that segment;
  (c) the re-query run (`--oracle-requery`) with (b) applied; its step is measured against `chunk_ref`, the plain
      chunk-and-chain re-run in the same job.
  python -m ff3d.eval.t15 --spec configs/t15_spec.json --out <dir>
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from ff3d.data import tapvid_npz
from ff3d.metrics.pose import umeyama
from ff3d.metrics.track3d import THRESHOLDS_M, apd, median_scale

CHUNK, OVERLAP = 48, 8


def segments(T: int) -> np.ndarray:
    stride = CHUNK - OVERLAP
    n = math.ceil((T - CHUNK) / stride) + 1 if T > CHUNK else 1
    return np.clip((np.arange(T) - OVERLAP // 2) // stride, 0, n - 1)


def metrics(p, g, valid, dyn):
    err = np.where(valid, np.linalg.norm(p - g, axis=-1), np.nan)
    return {"APD": apd(err, THRESHOLDS_M), "APD@0.05": apd(err, (0.05,)), "EPE": float(np.nanmean(err)),
            "APD_dyn": apd(err[:, dyn], THRESHOLDS_M) if dyn.any() else float("nan")}


def evaluate(gt, pred):
    valid = np.isfinite(gt).all(-1) & np.isfinite(pred).all(-1)
    g, p = np.nan_to_num(gt), np.nan_to_num(pred)
    p = median_scale(p, g, valid) * p
    dyn = np.nansum(np.linalg.norm(np.diff(gt, axis=0), axis=-1), axis=0) > 0.01
    seg = segments(len(p))
    pa, pb = p.copy(), p.copy()
    for k in np.unique(seg):
        sl = seg == k
        v = valid[sl]
        if not v.any():
            continue
        pa[sl] *= median_scale(p[sl], g[sl], v)
        if v.sum() >= 3:
            s, R, t = umeyama(p[sl][v], g[sl][v])
            pb[sl] = s * p[sl] @ R.T + t
    return {"base": metrics(p, g, valid, dyn), "scale": metrics(pa, g, valid, dyn), "sim3": metrics(pb, g, valid, dyn)}


def run_set(name_set, gt_dir, T, runs):
    out = {}
    for name, rdir in runs.items():
        rows = []
        for f in sorted((Path(rdir) / "pred" / name_set).glob("*.npz")):
            pr = np.load(f)
            seq = tapvid_npz.load(f"{gt_dir}/{f.stem}.npz", T, decode_all=False)
            rows.append(evaluate(seq.tracks_ref0[:, pr["query_idx"]], pr["traj"].astype(np.float64)))
        if not rows:
            continue
        out[name] = {"n": len(rows), **{o: {m: float(np.nanmean([r[o][m] for r in rows])) for m in rows[0][o]}
                                         for o in rows[0]}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    spec = json.loads(Path(args.spec).read_text())
    res = {}
    for s, cfg in spec.items():
        r = run_set(s, cfg["gt"], cfg["T"], cfg["runs"])
        ch, un = r["chunk"], r["uniform48"]
        gap = un["base"]["APD"] - ch["base"]["APD"]
        steps = {"(a) scale": ch["scale"]["APD"] - ch["base"]["APD"],
                 "(b) - (a) rigid": ch["sim3"]["APD"] - ch["scale"]["APD"]}
        if "requery" in r:  # against the chunk-and-chain re-run in the same job (same GPU and decoder batching)
            ref = r.get("chunk_ref", ch)
            steps["(c) - (b) hand-over"] = r["requery"]["sim3"]["APD"] - ref["sim3"]["APD"]
        r["gap_uniform48_minus_chunk"] = gap
        r["share_of_gap"] = {k: v / gap if gap else float("nan") for k, v in steps.items()}
        res[s] = r
        print(s, json.dumps({k: (v if not isinstance(v, dict) else
                                 {o: (round(x["APD"], 3) if isinstance(x, dict) else x) for o, x in v.items()})
                             for k, v in r.items()}), flush=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "t15.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
