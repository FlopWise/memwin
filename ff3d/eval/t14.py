"""T14 (its pre-registration): tracks scored in each frame's own camera and in 2D.

Per sequence: X̂ᶜ_t = w2c_pred_t · X̂_t (runner output `w2c_pred`, run units), one global median-norm scale on X̂ᶜ vs.
the ground-truth `tracks_cam` over all valid point-frames; 3D APD (standard, 0.05 m) and EPE in each frame's camera;
2D δ_avg (1-16 px at a 256-pixel width, ground-truth intrinsics, point-frames in front of the true camera, predicted
point behind the camera = miss); camera rotation error (deg) and centre error (m, same scale). World-frame APD / EPE
(the usual protocol) are recomputed for the reproduction check. Pairs: uniform − dense, paired bootstrap (10k, seed 0),
classified with the F1 margin as T13.
  python -m ff3d.eval.t14 --spec configs/t14_spec.json --out <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ff3d.data import tapvid_npz
from ff3d.eval.hard_tracks import apd_of, bootstrap
from ff3d.eval.t13 import PX, _mean, classify, project, to_cam
from ff3d.metrics.track3d import median_scale

METRICS = ("apd3d_cam", "apd3d_cam@0.05", "epe_cam", "delta2d_avg", "rot_err_deg", "centre_err_m", "apd_world",
           "epe_world")


def score(seq, idx, pr) -> dict:
    gt_c = seq.tracks_cam[:, idx].astype(np.float64)
    gt_w = seq.tracks_ref0[:, idx].astype(np.float64)
    X = pr["traj"].astype(np.float64)
    P = pr["w2c_pred"].astype(np.float64)
    out = {}
    # world frame, as the main protocol
    vw = np.isfinite(gt_w).all(-1) & np.isfinite(X).all(-1)
    sw = median_scale(np.nan_to_num(X), np.nan_to_num(gt_w), vw)
    ew = np.where(vw, np.linalg.norm(sw * np.nan_to_num(X) - np.nan_to_num(gt_w), axis=-1), np.nan)
    out["apd_world"], out["epe_world"] = apd_of(ew), float(np.nanmean(ew))
    # each frame's camera
    Xc = to_cam(P, X)
    v = np.isfinite(gt_c).all(-1) & np.isfinite(Xc).all(-1)
    s = median_scale(np.nan_to_num(Xc), np.nan_to_num(gt_c), v)
    Xc = s * Xc
    e3 = np.where(v, np.linalg.norm(Xc - gt_c, axis=-1), np.nan)
    out["apd3d_cam"], out["apd3d_cam@0.05"], out["epe_cam"] = apd_of(e3), apd_of(e3, (0.05,)), float(np.nanmean(e3))
    front = np.isfinite(gt_c).all(-1) & (gt_c[..., 2] > 1e-6)
    W = seq.video.shape[2]
    e2 = np.linalg.norm(project(seq.K_t, Xc) - project(seq.K_t, gt_c), axis=-1) * 256.0 / W
    e2 = np.where(np.isfinite(e2) & (Xc[..., 2] > 1e-6), e2, np.inf)
    out["delta2d_avg"] = apd_of(np.where(front, e2, np.nan), PX)
    # cameras (c2w): rotation angle and centre distance, centres at scale s
    G = np.linalg.inv(seq.w2c.astype(np.float64))
    C = np.linalg.inv(P)
    rel = np.einsum("tji,tjk->tik", C[:, :3, :3], G[:, :3, :3])
    ang = np.degrees(np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    out["rot_err_deg"] = float(np.nanmean(ang))
    out["centre_err_m"] = float(np.nanmean(np.linalg.norm(s * C[:, :3, 3] - G[:, :3, 3], axis=-1)))
    return out


def run_set(name: str, cfg: dict) -> dict:
    per = {lab: {} for lab in cfg["runs"]}
    for f in sorted(Path(cfg["gt"]).glob("*.npz")):
        seq = None
        for lab, rdir in cfg["runs"].items():
            pf = Path(rdir) / "pred" / name / f.name
            if not pf.exists():
                continue
            pr = np.load(pf)
            if "w2c_pred" not in pr.files:
                continue
            if seq is None:
                seq = tapvid_npz.load(str(f), cfg["T"], decode_all=False)
            per[lab][f.stem] = score(seq, pr["query_idx"], pr)
    summary = {lab: ({"n": len(d), **{m: _mean([r[m] for r in d.values()]) for m in METRICS}} if d else None)
               for lab, d in per.items()}
    pairs = {}
    for a, b in cfg.get("pairs", []):
        seqs = sorted(set(per[a]) & set(per[b]))
        pairs[f"{a} - {b}"] = {}
        for m in ("delta2d_avg", "apd3d_cam", "apd3d_cam@0.05", "apd_world"):
            bt = bootstrap([per[a][q][m] - per[b][q][m] for q in seqs])
            if bt["ci95"]:
                bt["class"] = classify(bt)
            pairs[f"{a} - {b}"][m] = bt
    return {"summary": summary, "pairs": pairs, "per_sequence": per}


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
        for p, d in res[name]["pairs"].items():
            print(name, p, {m: (round(b["mean_diff"], 3) if b["mean_diff"] is not None else None, b.get("class"))
                            for m, b in d.items()}, flush=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "t14.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
