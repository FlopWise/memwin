"""Convert Dynamic Replica sequences (left camera, 300 frames) into TAPVid-3D-format npz clips.

Tracks = the dataset's per-frame trajectory files (traj_3d_world, verts_inds_vis). Cameras follow OpenD4RT's
"dynamic_replica_v2" convention (R^T with an XY flip, NDC-isotropic intrinsics scaled by min(H, W)/2); the convention
is verified per sequence by reprojecting our camera-frame tracks onto the dataset's traj_2d (median < 1 px required).
Queries: up to --max-queries tracks visible at frame 0 and finite for the whole clip (seed 0). Frames stored as
JPEG (quality 95).
Usage: python scripts/data/make_dr_long.py --root data/dynamic_replica/test --ann <frame_annotations_test.jgz> --out data/dr_long/test_T300
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--ann", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--camera", default="left")
ap.add_argument("--max-queries", type=int, default=1024)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--start", type=int, default=0, help="first frame of the clip (queries are taken at this frame)")
ap.add_argument("--frames", type=int, default=0, help="clip length (0 = to the end of the sequence)")
args = ap.parse_args()

FLIP = np.diag([-1.0, -1.0, 1.0])


def camera(vp, h, w):
    s = 0.5 * min(h, w)
    fx, fy = vp["focal_length"][0] * s, vp["focal_length"][1] * s
    cx = 0.5 * (w - 1) * (1 - vp["principal_point"][0])
    cy = 0.5 * (h - 1) * (1 - vp["principal_point"][1])
    w2c = np.eye(4)
    w2c[:3, :3] = FLIP @ np.asarray(vp["R"]).T
    w2c[:3, 3] = FLIP @ np.asarray(vp["T"])
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]), w2c


ann = json.loads(gzip.open(args.ann).read())
by_seq = defaultdict(list)
for a in ann:
    if a["camera_name"] == args.camera:
        by_seq[a["sequence_name"]].append(a)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
root = Path(args.root)
for name, frames in sorted(by_seq.items()):
    frames.sort(key=lambda a: a["frame_number"])
    frames = frames[args.start:(args.start + args.frames) if args.frames else None]
    if not (root / frames[0]["trajectories"]["path"]).exists():
        print(f"skip {name}: data not extracted")
        continue
    h, w = frames[0]["image"]["size"]
    trajs = [torch.load(root / f["trajectories"]["path"], map_location="cpu") for f in frames]
    Xw = np.stack([t["traj_3d_world"].numpy() for t in trajs]).astype(np.float64)    # (T, N, 3)
    vis = np.stack([t["verts_inds_vis"].numpy().astype(bool) for t in trajs])        # (T, N)
    t2d = np.stack([t["traj_2d"].numpy()[..., :2] for t in trajs]).astype(np.float64)
    cams = [camera(f["viewpoint"], h, w) for f in frames]
    K = np.stack([c[0] for c in cams])
    w2c = np.stack([c[1] for c in cams])
    cand = np.nonzero(vis[0] & np.isfinite(Xw).all((0, 2)))[0]
    rng = np.random.default_rng(args.seed)
    q = np.sort(rng.choice(cand, size=min(args.max_queries, len(cand)), replace=False))
    Xc = np.einsum("tij,tnj->tni", w2c[:, :3, :3], Xw[:, q]) + w2c[:, None, :3, 3]
    uv = np.einsum("tij,tnj->tni", K, Xc)
    uv = uv[..., :2] / uv[..., 2:3]
    reproj = np.linalg.norm(uv - t2d[:, q], axis=-1)[vis[:, q]]
    assert np.median(reproj) < 1.0, f"{name}: median reprojection error {np.median(reproj):.2f}px (camera convention?)"
    jpegs = np.array([cv2.imencode(".jpg", cv2.imread(str(root / f["image"]["path"])),
                                   [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes() for f in frames], dtype=object)
    assert np.allclose(K, K[0], atol=1e-3)
    meta = {"source": f"DynamicReplica/{name}/{args.camera}", "start": args.start, "frames": len(frames), "n_candidates": int(len(cand)),
            "n_queries": int(len(q)), "seed": args.seed, "hw": [h, w], "jpeg_quality": 95,
            "median_reproj_px": float(np.median(reproj)),
            "query_rule": "visible at frame 0 and finite for all frames; uniform random subset"}
    np.savez(out / f"{name}_{args.camera}.npz", images_jpeg_bytes=jpegs, tracks_XYZ=Xc.astype(np.float32),
             visibility=vis[:, q], fx_fy_cx_cy=np.array([K[0, 0, 0], K[0, 1, 1], K[0, 0, 2], K[0, 1, 2]]),
             extrinsics_w2c=w2c, meta=json.dumps(meta))
    print(json.dumps(meta))
