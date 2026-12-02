"""Convert PointOdyssey sequences into TAPVid-3D-format npz clips for long-horizon evaluation.

For each sequence: take frames [start, start+T), sample up to --max-queries tracks that are valid and
visible at the clip's first frame (fixed seed), and write images (JPEG bytes), tracks in each frame's
camera coordinates, visibility, intrinsics and world-to-camera extrinsics. The selection rule is ours
(Point4D does not specify its query sampling); it is recorded in each file's `meta` field.

Usage: python scripts/data/make_po_long.py --split test --frames 200 --out data/po_long/test_T200
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data/pointodyssey")
ap.add_argument("--split", default="test")
ap.add_argument("--frames", type=int, default=200)
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--max-queries", type=int, default=1024)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
ap.add_argument("--reverse", action="store_true", help="process sequences in reverse order (second worker on the same set)")
args = ap.parse_args()

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
seqs = sorted(p for p in (Path(args.root) / args.split).iterdir() if (p / "anno.npz").exists())
for seq in (seqs[::-1] if args.reverse else seqs):
    if (out / f"{seq.name}.npz").exists():  # deterministic output already written (resume)
        continue
    anno = np.load(seq / "anno.npz", allow_pickle=True)
    if anno["trajs_3d"].ndim != 3 or anno["trajs_3d"].shape[1] == 0:
        # some PointOdyssey train sequences (e.g. "character*") ship without 3D trajectories; skip, don't abort
        print(f"skip {seq.name}: trajs_3d has shape {anno['trajs_3d'].shape}")
        continue
    T_all = anno["trajs_3d"].shape[0]
    if T_all < args.start + args.frames:
        print(f"skip {seq.name}: {T_all} frames")
        continue
    sl = slice(args.start, args.start + args.frames)
    xyz_w = anno["trajs_3d"][sl].astype(np.float64)       # (T, N, 3) world
    valid = anno["valids"][sl].astype(bool)                # (T, N)
    vis = anno["visibs"][sl].astype(bool) & valid
    K_all = anno["intrinsics"][sl].astype(np.float64)
    w2c = anno["extrinsics"][sl].astype(np.float64)
    K = K_all[0]  # some PointOdyssey sequences zoom, so per-frame intrinsics are stored as well

    cand = np.nonzero(vis[0] & valid.all(0))[0]  # visible at t=0 and GT defined for the whole clip
    rng = np.random.default_rng(args.seed)
    q = np.sort(rng.choice(cand, size=min(args.max_queries, len(cand)), replace=False))
    xyz_c = np.einsum("tij,tnj->tni", w2c[:, :3, :3], xyz_w[:, q]) + w2c[:, None, :3, 3]
    # Convention check: our camera-frame tracks must reproject onto PointOdyssey's own 2D tracks.
    uv = np.einsum("tij,tnj->tni", K_all, xyz_c)
    uv = uv[..., :2] / uv[..., 2:3]
    reproj = np.linalg.norm(uv - anno["trajs_2d"][sl][:, q], axis=-1)[vis[:, q]]
    assert np.median(reproj) < 1.0, f"{seq.name}: median reprojection error {np.median(reproj):.2f}px"

    frames = sorted((seq / "rgbs").glob("rgb_*.jpg"))[sl]
    jpegs = np.array([f.read_bytes() for f in frames], dtype=object)
    assert len(jpegs) == args.frames
    h, w = cv2.imdecode(np.frombuffer(jpegs[0], np.uint8), cv2.IMREAD_COLOR).shape[:2]
    meta = {"source": f"PointOdyssey/{args.split}/{seq.name}", "start": args.start, "frames": args.frames,
            "n_candidates": int(len(cand)), "n_queries": int(len(q)), "seed": args.seed, "hw": [h, w],
            "query_rule": "visible at clip frame 0 and valid for all clip frames; uniform random subset"}
    tmp = out / f"{seq.name}.{os.getpid()}.tmp.npz"  # per-process: two workers may meet on one sequence
    np.savez(tmp, images_jpeg_bytes=jpegs, tracks_XYZ=xyz_c.astype(np.float32),
             visibility=vis[:, q], fx_fy_cx_cy=np.array([K[0, 0], K[1, 1], K[0, 2], K[1, 2]]),
             intrinsics_per_frame=K_all.astype(np.float32),
             extrinsics_w2c=w2c, meta=json.dumps(meta))
    tmp.replace(out / f"{seq.name}.npz")  # atomic
    print(json.dumps(meta))
