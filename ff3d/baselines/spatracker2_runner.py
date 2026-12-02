"""Run SpatialTrackerV2 (third_party/spatracker2, pinned) on TAPVid-format sequences and save track predictions.

Runs inside third_party/spatracker2/.venv. Follows the released long-video evaluator (evaluation/eval_dyn.py), RGB
mode, offline tracker: frames go through `preprocess_image` (crop mode: width 518, height rounded to a multiple of 14,
no crop for landscape / square frames); the front model (VGGT4Track, "Yuxihenry/SpatialTrackerV2_Front") runs on
windows of 60 frames with 16 overlapping, chained by its affine-invariant scale alignment and the overlap's first pose;
the tracker ("Yuxihenry/SpatialTrackerV2-Offline") runs with S_wind = 500, vo_points = 1024, iters_track = 6,
query_no_BA, stage 1, support_frame = T - 1, replace_ratio 0.2, bf16 autocast — all as in eval_dyn.py. Differences:
every frame is used (eval_dyn subsamples DyCheck by 2), the queries are our frame-0 queries (scaled to the model
resolution) instead of a grid, and full_point = True (T11 amendment A2): with full_point = False the tracker drops
queries whose depth confidence is below 0.5 and pads with random duplicates of the others, so its output tracks no
longer correspond to the input queries (harmless for eval_dyn's grid, fatal for per-query scoring); with given depth
full_point changes nothing else. Output: 3D tracks (c2w applied, as eval_dyn's `coords`) re-expressed in the frame-0
camera.

T22 options (defaults = T11): --checkpoint online (Yuxihenry/SpatialTrackerV2-Online), --s-wind / --overlap for the
tracker window (default: S_wind 500 as eval_dyn.py, overlap from the checkpoint config).

Usage: python -m ff3d.baselines.spatracker2_runner --inputs '<glob>' --num-frames 64 --out <dir>
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "spatracker2"))

from ff3d.utils.runctl import cap_gpu_memory, check_pause, done, save_npz_atomic  # noqa: E402
from ff3d.data import tapvid_npz  # noqa: E402
from models.SpaTrackV2.models.predictor import Predictor  # noqa: E402
from models.moge.train.losses import affine_invariant_global_loss  # noqa: E402
from models.SpaTrackV2.models.vggt4track.models.vggt_moe import VGGT4Track  # noqa: E402
from models.SpaTrackV2.models.vggt4track.utils.load_fn import preprocess_image  # noqa: E402

WIND, OVERLAP = 60, 16          # front-model windows (eval_dyn.py)
S_WIND, VO_POINTS, ITERS = 500, 1024, 6


@torch.no_grad()
def front(model, video: torch.Tensor):
    """eval_dyn.py's chained front-model pass. video: (T, 3, H, W) float 0-255 at model resolution."""
    T_vid, _, H, W = video.shape
    non_overlap = WIND - OVERLAP
    wind_num = max((T_vid - WIND) // non_overlap + 1, 1)
    if (wind_num - 1) * non_overlap + WIND < T_vid:
        wind_num += 1
    points = np.zeros((T_vid, H, W, 3))
    extrs_l = np.zeros((T_vid, 4, 4))
    intrs_l = np.zeros((T_vid, 3, 3))
    unc_l = np.zeros((T_vid, H, W))
    for i in range(wind_num):
        s, e = i * non_overlap, i * non_overlap + WIND
        clip = video[s:e].float().clone()[None]
        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            if i > 0:
                ov = min(OVERLAP, depth_len)
                prev = intrs_l[s:s + ov]
                fx_prev, fy_prev = prev[:, 0, 0], prev[:, 1, 1]
            else:
                fx_prev = fy_prev = None
            pred = model(clip.cuda() / 255, fx_prev=fx_prev, fy_prev=fy_prev)
        depth_len = pred["points_map"].squeeze(0).shape[0]
        extrs = pred["poses_pred"].squeeze(0).float().cpu().numpy()
        unc = pred["unc_metric"].squeeze(0).float().cpu().numpy() > 0.5
        if i == 0:
            points[s:e] = pred["points_map"].squeeze(0).float().cpu().numpy()
            extrs_l[s:e] = extrs
            intrs_l[s:e] = pred["intrs"].squeeze(0).float().cpu().numpy()
            unc_l[s:e] = unc
        else:
            nxt = pred["points_map"][:ov].cuda().float().clone()
            prv = torch.from_numpy(points[s:s + ov]).cuda().float()
            mask = torch.from_numpy(unc_l[s:s + ov]).cuda().bool()
            _, _, scale_x = affine_invariant_global_loss(nxt, prv, mask, align_resolution=32)
            cur = pred["points_map"].clone() * scale_x.mean()
            points[s:e] = cur.squeeze(0).float().cpu().numpy()
            intrs_l[s:e] = pred["intrs"].squeeze(0).float().cpu().numpy()
            unc_l[s:e] = unc
            extrs_l[s:e] = extrs_l[s:s + ov][:1] @ extrs
    return points[..., 2].astype(np.float32), intrs_l.astype(np.float32), extrs_l.astype(np.float32), unc_l.astype(bool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-frames", type=int, default=None)
    ap.add_argument("--checkpoint", choices=("offline", "online"), default="offline")
    ap.add_argument("--s-wind", type=int, default=S_WIND)
    ap.add_argument("--overlap", type=int, default=None, help="tracker window overlap (default: checkpoint config)")
    args = ap.parse_args()
    torch.manual_seed(0)
    cap_gpu_memory()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fm = VGGT4Track.from_pretrained("Yuxihenry/SpatialTrackerV2_Front").eval().cuda()
    model = Predictor.from_pretrained(f"Yuxihenry/SpatialTrackerV2-{args.checkpoint.capitalize()}")
    model.spatrack.track_num = VO_POINTS
    model.S_wind = args.s_wind
    if args.overlap is not None:
        model.overlap = args.overlap
    print(json.dumps({"checkpoint": args.checkpoint, "S_wind": model.S_wind, "overlap": model.overlap}), flush=True)
    model.eval()
    model.to("cuda")

    for p in sorted(glob.glob(args.inputs)):
        check_pause("before " + Path(p).stem)
        if done(out / f"{Path(p).stem}.npz"):
            continue
        seq = tapvid_npz.load(p, args.num_frames)
        idx, uv = tapvid_npz.first_frame_queries(seq)
        if len(idx) == 0:
            print(json.dumps({"seq": seq.name, "skipped": "no frame-0 visible queries"}), flush=True)
            continue
        h0, w0 = seq.video.shape[1:3]
        video = preprocess_image(torch.from_numpy(seq.video).permute(0, 3, 1, 2).float())
        H, W = video.shape[-2:]
        assert H <= 518 or w0 >= h0, "portrait frames would be cropped"
        q = uv * [W / w0, H / h0]
        queries = np.concatenate([np.zeros((len(q), 1)), q], 1).astype(np.float32)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.time()
        try:
            depth, intrs, extrs, unc = front(fm, video)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                c2w, _, _, _, track3d, _, vis, _, _ = model.forward(
                    video, depth=depth, intrs=intrs, extrs=extrs, queries=queries, fps=1, full_point=True,
                    iters_track=ITERS, query_no_BA=True, fixed_cam=False, stage=1, unc_metric=unc,
                    support_frame=len(video) - 1, replace_ratio=0.2)
        except torch.cuda.OutOfMemoryError:
            print(json.dumps({"seq": seq.name, "T": len(video), "oom": True,
                              "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30}), flush=True)
            torch.cuda.empty_cache()
            continue
        torch.cuda.synchronize()
        dt = time.time() - t0
        c2w = c2w.float().cpu()
        Xw = torch.einsum("tij,tnj->tni", c2w[:, :3, :3], track3d[:, :, :3].float().cpu()) + c2w[:, None, :3, 3]
        w2c0 = torch.linalg.inv(c2w[0])
        traj = (torch.einsum("ij,tnj->tni", w2c0[:3, :3], Xw) + w2c0[:3, 3]).numpy()
        save_npz_atomic(out / f"{seq.name}.npz", query_idx=idx, traj=traj.astype(np.float32),
                        vis=vis.float().cpu().numpy().squeeze(-1) if vis.ndim == 3 else vis.float().cpu().numpy(),
                        seconds=dt, peak_mem_gb=torch.cuda.max_memory_allocated() / 2**30, num_frames=len(video))
        print(json.dumps({"seq": seq.name, "T": len(video), "N": len(idx), "sec": round(dt, 1),
                          "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}), flush=True)


if __name__ == "__main__":
    main()
