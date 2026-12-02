"""Run Point4D (third_party/point4d, pinned) on TAPVid-3D-format sequences and save raw predictions.

Runs inside third_party/point4d/.venv. Writes one npz per sequence with the query indices, predicted
trajectories in frame-0 camera coordinates (Point4D's own scale) and timing; scoring happens in the
main env (ff3d.eval.score_tracks) so every method is scored by the same code.

Usage:
  python -m ff3d.baselines.point4d_runner --inputs 'data/worldtrack/worldtrack_release/po_mini/*.npz' \
      --num-frames 64 --chunk-size 48 --overlap 8 --out runs/<run>/pred/po_mini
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
sys.path.insert(0, str(ROOT / "third_party" / "point4d"))

from ff3d.utils.runctl import check_pause, done, save_npz_atomic  # noqa: E402
from ff3d.data import tapvid_npz  # noqa: E402
from ff3d.utils.cams import interp_c2w  # noqa: E402
from point4d.inference import LongTrackConfig, track_long_video  # noqa: E402
from point4d.loader import load_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True, help="glob of npz sequences")
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-frames", type=int, default=None)
    ap.add_argument("--chunk-size", type=int, default=48)
    ap.add_argument("--overlap", type=int, default=8)
    ap.add_argument("--checkpoint", default=os.path.join(os.environ.get("FF3D_CKPT", "checkpoints"), "point4d", "point4d_final.pt"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--image-hw", type=int, nargs=2, default=None,
                    help="model input (H W); default = Point4D's LongTrackConfig (294 518), which ignores aspect ratio")
    ap.add_argument("--uniform", type=int, default=0,
                    help="if > 0: encode only this many frames evenly spaced over the clip (frame 0 and the last frame "
                         "included; one chunk when it is <= --chunk-size) and interpolate tracks linearly in time, as "
                         "opend4rt_runner --uniform")
    ap.add_argument("--query-chunk-size", type=int, default=None,
                    help="queries per decoder call (default: LongTrackConfig's 40000); smaller on GPUs where the "
                         "decoder's attention at 40000 queries does not fit (RTX 6000 Ada)")
    ap.add_argument("--save-cams", action="store_true",
                    help="T14: also save w2c_pred (T, 4, 4) from Point4D's per-frame cameras composed with the chunk "
                         "Sim(3) (track_long_video(return_geometry=True)); interpolated to frames not encoded")
    ap.add_argument("--memwin", type=int, nargs=2, default=None, metavar=("L", "M"),
                    help="T32: memory windows (ff3d.methods.point4d_memwin + the frozen ff3d.methods.reanchor.track, "
                         "policy fixed, spread memory): blocks of L frames, M memory keyframes, window = 1 + M + L")
    ap.add_argument("--oracle-requery", action="store_true",
                    help="T15 (c): re-initialise the queries at every chunk hand-over from the ground truth "
                         "(ff3d.methods.point4d_requery); an oracle, not a method")
    args = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(
        config_path=str(ROOT / "third_party/point4d/configs/point4d_vitg_3door.yaml"),
        checkpoint_path=args.checkpoint,
        device="cuda",
    )
    cfg = LongTrackConfig(chunk_size=args.chunk_size, overlap=args.overlap)
    if args.image_hw:
        cfg.image_hw = tuple(args.image_hw)
    if args.query_chunk_size:
        cfg.query_chunk_size = args.query_chunk_size
    H, W = cfg.image_hw

    paths = sorted(glob.glob(args.inputs))[: args.limit]
    for p in paths:
        check_pause("before " + Path(p).stem)
        if done(out / f"{Path(p).stem}.npz"):
            continue
        seq = tapvid_npz.load(p, args.num_frames)
        idx, uv = tapvid_npz.first_frame_queries(seq)
        if len(idx) == 0:  # OpenD4RT's evaluator skips these too
            print(json.dumps({"seq": seq.name, "skipped": "no frame-0 visible queries"}), flush=True)
            continue
        h0, w0 = seq.video.shape[1:3]
        # Point4D resizes frames to (H, W) without cropping, so pixel coords scale per axis.
        uv_model = (uv * [W / w0, H / h0]).astype(np.float32)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.time()
        T_full = len(seq.video)
        keep = (np.unique(np.linspace(0, T_full - 1, args.uniform).round().astype(int)) if args.uniform > 0
                else np.arange(T_full))
        extra = {}
        if args.memwin:
            assert args.uniform == 0 and not args.save_cams and not args.oracle_requery
            from ff3d.methods.point4d_memwin import Point4DAdapter
            from ff3d.methods.reanchor import track
            L, M = args.memwin
            assert 1 + M + L <= cfg.chunk_size, "window longer than Point4D's chunk"
            adapter = Point4DAdapter(model, seq.video, cfg, torch.device("cuda"))
            traj, stats = track(adapter, T_full, uv_model.astype(np.float64), L=L, policy="fixed", mem=M,
                                mem_mode="spread")
            conf = np.full(traj.shape[:2], np.nan, dtype=np.float32)
            extra["stats"] = json.dumps({**stats, "windows": adapter.n_windows})
        elif args.oracle_requery:
            assert args.uniform == 0
            from ff3d.methods.point4d_requery import track_long_video_requery
            cam = seq.tracks_cam[:, idx].astype(np.float64)
            pix = np.einsum("tij,tnj->tni", seq.K_t, cam)
            gt_uv = pix[..., :2] / pix[..., 2:3] * [W / w0, H / h0]
            traj, conf, n_req = track_long_video_requery(model, seq.video, uv_model, cfg,
                                                         seq.tracks_ref0[:, idx].astype(np.float64), cam, gt_uv,
                                                         torch.device("cuda"))
            extra["n_requeried"] = np.array(n_req)
        elif args.save_cams:
            traj, conf, geom = track_long_video(model, seq.video[keep], uv_model, cfg, return_geometry=True)
            c2w = np.tile(np.eye(4), (len(keep), 1, 1))
            c2w[:, :3, :3], c2w[:, :3, 3] = geom["cam_R"], geom["cam_t"]
            if len(keep) < T_full:
                c2w = interp_c2w(c2w, keep, T_full)
            extra["w2c_pred"] = np.linalg.inv(c2w)
        else:
            traj, conf = track_long_video(model, seq.video[keep], uv_model, cfg)
        torch.cuda.synchronize()
        dt = time.time() - t0
        if args.uniform > 0:  # linear interpolation in time to every frame
            t = np.arange(T_full)
            traj = np.stack([np.stack([np.interp(t, keep, traj[:, i, c]) for c in range(3)], -1)
                             for i in range(traj.shape[1])], 1)
            conf = np.stack([np.interp(t, keep, conf[:, i]) for i in range(conf.shape[1])], 1)
        save_npz_atomic(
            out / f"{seq.name}.npz", query_idx=idx, traj=traj.astype(np.float32), conf=conf.astype(np.float32),
            seconds=dt, peak_mem_gb=torch.cuda.max_memory_allocated() / 2**30, num_frames=len(seq.video), **extra,
        )
        print(json.dumps({"seq": seq.name, "T": len(seq.video), "N": len(idx), "sec": round(dt, 2)}), flush=True)


if __name__ == "__main__":
    main()
