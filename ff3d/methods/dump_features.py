"""E02 data: run fixed-anchor UniQuery4R windows with per-(track, frame) features and save GT targets.

Runs inside third_party/uniquery4r/.venv. One npz per clip with
  feats (T, N, F) float16   — ff3d.methods.reanchor.feat_names(depth_test), also written to FEAT_NAMES.json
  traj (T, N, 3) float32    — predictions (frame-0 camera, model scale)
  state (T, N) int8         — GT: 0 visible, 1 occluded but inside the image, 2 outside the image
  err (T, N) float32        — |s·pred − gt| / median GT depth, s = the evaluation's global median-norm scale
  depth_ref_pred            — median predicted depth (to convert normalised σ to prediction units)
Usage: python -m ff3d.methods.dump_features --inputs '<glob>' --num-frames 500 --out data/e02/train_T500
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "uniquery4r"))

from ff3d.utils.runctl import check_pause, done, save_npz_atomic  # noqa: E402
from ff3d.baselines.uniquery4r_runner import PATCH, preprocess  # noqa: E402
from ff3d.data import tapvid_npz  # noqa: E402
from ff3d.eval.analyze_tracks import in_frame  # noqa: E402
from ff3d.methods.reanchor import UniQuery4RAdapter, feat_names, track  # noqa: E402
from ff3d.metrics.track3d import median_scale  # noqa: E402
from uniquery4r.models.uniquery4r import UniQuery4R  # noqa: E402


def targets(seq, idx, traj):
    gt = seq.tracks_ref0[:, idx]
    inside = in_frame(seq.tracks_cam[:, idx], seq.K_t, seq.video.shape[1:3])
    vis = seq.visibility[:, idx]
    state = np.where(vis, 0, np.where(inside, 1, 2)).astype(np.int8)
    valid = np.isfinite(gt).all(-1) & np.isfinite(traj).all(-1)
    s = median_scale(np.nan_to_num(traj), np.nan_to_num(gt), valid)
    zref = float(np.median(seq.tracks_cam[:, idx, 2][valid & (seq.tracks_cam[:, idx, 2] > 0)]))
    err = np.where(valid, np.linalg.norm(s * np.nan_to_num(traj) - np.nan_to_num(gt), axis=-1) / zref, np.nan)
    return state, err.astype(np.float32), s, zref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-frames", type=int, default=None)
    ap.add_argument("--L", type=int, default=32)
    ap.add_argument("--mem", type=int, default=8, help="memory keyframes per window (E01 iteration 1)")
    ap.add_argument("--ens-offset", type=int, default=0, help="if > 0, also run with shifted blocks and save the spread")
    ap.add_argument("--reverse", action="store_true", help="process clips in reverse order (second worker on the same set)")
    ap.add_argument("--depth-test", action="store_true", help="add the E05 z-buffer features (log_zratio, surf_conf)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--checkpoint", default=os.path.join(os.environ.get("FF3D_CKPT", "checkpoints"), "uniquery4r", "uniquery4r.pth"))
    args = ap.parse_args()
    torch.manual_seed(0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = UniQuery4R(patch_size=PATCH).eval()
    model.load_checkpoint(args.checkpoint, strict=True)
    model = model.cuda()
    (out / "FEAT_NAMES.json").write_text(json.dumps(feat_names(args.depth_test)))
    files = sorted(glob.glob(args.inputs))[args.shard::args.nshards]
    for p in (files[::-1] if args.reverse else files):
        check_pause("before " + Path(p).stem)
        if done(out / f"{Path(p).stem}.npz"):
            continue
        name = Path(p).stem
        seq = tapvid_npz.load(p, args.num_frames)
        idx, uv = tapvid_npz.first_frame_queries(seq)
        if len(idx) == 0:
            continue
        imgs, (th, tw) = preprocess(seq.video)
        h0, w0 = seq.video.shape[1:3]
        t0 = time.time()
        traj, stats, feats = track(UniQuery4RAdapter(model, imgs, depth_test=args.depth_test), len(imgs), uv * [tw / w0, th / h0],
                                   L=args.L, policy="fixed", mem=args.mem, want_feat=True)
        state, err, s, zref = targets(seq, idx, traj)
        zp = traj[..., 2][np.isfinite(traj[..., 2]) & (traj[..., 2] > 0)]
        dref = float(np.median(zp)) if zp.size else np.nan
        extra = {}
        if args.ens_offset > 0:
            traj2, _ = track(UniQuery4RAdapter(model, imgs), len(imgs), uv * [tw / w0, th / h0], L=args.L,
                             policy="fixed", mem=args.mem, offset=args.ens_offset)
            extra["ens_spread"] = (np.linalg.norm(traj - traj2, axis=-1) / dref).astype(np.float32)
        save_npz_atomic(out / f"{name}.npz", feats=feats.astype(np.float16), traj=traj.astype(np.float32),
                            state=state, err=err, query_idx=idx, scale=s, depth_ref_gt=zref,
                            depth_ref_pred=dref, **extra)
        print(json.dumps({"seq": name, "T": len(imgs), "N": len(idx), "sec": round(time.time() - t0, 1),
                          "state_frac": np.bincount(state.ravel(), minlength=3).tolist()}), flush=True)


if __name__ == "__main__":
    main()
