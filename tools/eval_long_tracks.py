#!/usr/bin/env python3
"""Burst-aware evaluation of long-video 3D point tracks (numpy only).

One file per clip in each directory. Ground truth (TAPVid-3D keys): tracks_XYZ (T, N, 3) in each frame's camera, visibility
(T, N), extrinsics_w2c (T, 4, 4) if the camera moves. Prediction: traj (T, N, 3) in the first frame's camera, query_idx (N)
optional. One global median-norm scale per clip. A clip's reference interpolation keeps K_ref evenly spaced ground-truth
frames and interpolates linearly; it costs no model. Reported per clip and as means over clips:
  apd        fraction of point-frames within {0.1, 0.3, 0.5, 1.0} m (averaged), all tracks
  strong     apd on tracks that move at least 10 cm
  burst      apd on the point-frames where the reference interpolation misses by at least 5 cm
  bi         among point-frames where it misses a threshold, the fraction within it, averaged over thresholds with >= 100 such
             point-frames (beyond interpolation)
  hard       apd on tracks whose mean reference-interpolation error is at least 5 cm, for comparison; it dilutes bursty motion
  vis, occ, out   apd per ground-truth state (visible, occluded in the image, out of frame), if the intrinsics are given

  python tools/eval_long_tracks.py --gt <dir> --pred <dir> [--kref 32] [--out metrics.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

THS = (0.1, 0.3, 0.5, 1.0)


def ref0(z):
    X = np.asarray(z["tracks_XYZ"], np.float64)
    if "extrinsics_w2c" not in z.files:
        return X
    W = np.asarray(z["extrinsics_w2c"], np.float64)
    c2w = np.linalg.inv(W @ np.linalg.inv(W[0]))
    return np.einsum("tij,tnj->tni", c2w[:, :3, :3], X) + c2w[:, None, :3, 3]


def interp(gt, K):
    T = len(gt)
    keep = np.unique(np.linspace(0, T - 1, K).round().astype(int))
    j = np.clip(np.searchsorted(keep, np.arange(T), side="right") - 1, 0, len(keep) - 2)
    w = (np.arange(T) - keep[j]) / (keep[j + 1] - keep[j])
    return (1 - w)[:, None, None] * gt[keep[j]] + w[:, None, None] * gt[keep[j + 1]]


def apd(e):
    e = e[np.isfinite(e)]
    return float(np.mean([(e < t).mean() for t in THS])) if e.size else None


def clip_metrics(z, pred, kref):
    gt = ref0(z)
    if "query_idx" in pred.files:
        q = pred["query_idx"]
        gt, vis, cam = gt[:, q], np.asarray(z["visibility"], bool)[:, q], np.asarray(z["tracks_XYZ"], np.float64)[:, q]
    else:
        vis, cam = np.asarray(z["visibility"], bool), np.asarray(z["tracks_XYZ"], np.float64)
    P = np.asarray(pred["traj"], np.float64)
    ok = np.isfinite(gt).all(-1) & np.isfinite(P).all(-1)
    g, p = np.linalg.norm(gt[ok], axis=-1), np.linalg.norm(P[ok], axis=-1)
    s = np.median(g) / max(np.median(p), 1e-9)
    e = np.where(ok, np.linalg.norm(s * np.nan_to_num(P) - np.nan_to_num(gt), axis=-1), np.nan)
    o = np.linalg.norm(interp(np.nan_to_num(gt), kref) - np.nan_to_num(gt), axis=-1)
    disp = np.nanmax(np.where(ok, np.linalg.norm(np.nan_to_num(gt) - np.nan_to_num(gt[:1]), axis=-1), np.nan), axis=0)
    strong, hard = np.nan_to_num(disp) >= 0.10, o.mean(0) >= 0.05
    r = {"apd": apd(e), "epe": float(np.nanmean(e)), "strong": apd(e[:, strong]) if strong.any() else None}
    r["burst"] = apd(e[o >= 0.05]) if (o >= 0.05).sum() >= 100 else None
    r["hard"] = apd(e[:, hard]) if hard.sum() >= 20 else None
    bi = [float((e[(o >= t) & ok] < t).mean()) for t in THS if ((o >= t) & ok).sum() >= 100]
    r["bi"] = float(np.mean(bi)) if bi else None
    if "fx_fy_cx_cy" in z.files:
        fx, fy, cx, cy = np.asarray(z["fx_fy_cx_cy"], np.float64)
        h = 2 * cy + 1
        with np.errstate(divide="ignore", invalid="ignore"):
            u, v = fx * cam[..., 0] / cam[..., 2] + cx, fy * cam[..., 1] / cam[..., 2] + cy
        w = 2 * cx + 1
        inside = (cam[..., 2] > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        r["vis"], r["occ"], r["out"] = apd(e[vis]), apd(e[~vis & inside]), apd(e[~inside])
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True); ap.add_argument("--pred", required=True); ap.add_argument("--kref", type=int, default=32); ap.add_argument("--out")
    a = ap.parse_args()
    per = {}
    for f in sorted(Path(a.pred).glob("*.npz")):
        per[f.stem] = clip_metrics(np.load(Path(a.gt) / f.name, allow_pickle=True), np.load(f), a.kref)
    keys = sorted({k for v in per.values() for k in v})
    mean = {k: float(np.mean([v[k] for v in per.values() if v.get(k) is not None])) for k in keys if any(v.get(k) is not None for v in per.values())}
    print(json.dumps({"clips": len(per), **mean}, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps({"mean": mean, "per_clip": per}, indent=1))


if __name__ == "__main__":
    main()
