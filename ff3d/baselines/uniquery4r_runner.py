"""Run UniQuery4R (third_party/uniquery4r, pinned) on TAPVid-format sequences and save track predictions.

Runs inside third_party/uniquery4r/.venv. Follows the released scripts/infer_4d.py: the whole clip is encoded
in one pass, frames are resized with the repo's keep-ratio rule (no crop, sides multiple of 14, max side 504),
and queries use the model's sparse `query_uv` path (documented upstream as the WorldTrack eval path): the track
at frame t is `warp3d` of pair (0, t); frame 0 uses the self-pair `global_points`. UV convention as the repo's
query bank: model-resolution pixel / (size - 1). Coordinates are UniQuery4R's world frame = frame-0 camera.

Usage: python -m ff3d.baselines.uniquery4r_runner --inputs '<glob>' --num-frames 64 --out <dir>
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
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "uniquery4r"))

from ff3d.utils.runctl import cap_gpu_memory, check_pause, done, save_npz_atomic  # noqa: E402
from ff3d.data import tapvid_npz  # noqa: E402
from ff3d.utils.cams import interp_c2w  # noqa: E402
from ff3d.methods import adaptive, multigrid  # noqa: E402
from uniquery4r.models.uniquery4r import UniQuery4R  # noqa: E402
from uniquery4r.utils.load_fn import _keep_ratio_target_shape  # noqa: E402

PATCH, MAX_SIZE = 14, 504


def preprocess(video: np.ndarray):
    h, w = video.shape[1:3]
    th, tw = _keep_ratio_target_shape(h, w, MAX_SIZE, PATCH)
    frames = [torch.from_numpy(np.asarray(Image.fromarray(f).resize((tw, th), Image.Resampling.BICUBIC))) for f in video]
    return torch.stack(frames).permute(0, 3, 1, 2).float() / 255.0, (th, tw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-frames", type=int, default=None)
    ap.add_argument("--checkpoint", default=os.path.join(os.environ.get("FF3D_CKPT", "checkpoints"), "uniquery4r", "uniquery4r.pth"))
    ap.add_argument("--stride", type=int, default=1,
                    help="encode only every stride-th frame (frame 0 always) and interpolate tracks linearly in time "
                         "(memory-matched whole-clip baseline; 1 = all frames, the official setting)")
    ap.add_argument("--uniform", type=int, default=0,
                    help="if > 0: encode only this many frames evenly spaced over the clip (first and last included) and "
                         "interpolate tracks linearly in time (E07 baseline); overrides --stride")
    ap.add_argument("--adaptive", default="",
                    help="T17: 'rho:stat' (stat mean | p90): two-pass motion-adaptive choice of the --uniform K frames")
    ap.add_argument("--multigrid", type=int, default=1,
                    help="T23: M interleaved uniform grids of --uniform K frames, one encoding each, merged by "
                         "ff3d.methods.multigrid (1 = uniform-K)")
    ap.add_argument("--save-cams", action="store_true",
                    help="T14: also save w2c_pred (T, 4, 4) from the camera head (`extrinsic`, frame 0 = identity); "
                         "frames not encoded get interpolated cameras (ff3d.utils.cams.interp_c2w)")
    args = ap.parse_args()
    cap_gpu_memory()
    torch.manual_seed(0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = UniQuery4R(patch_size=PATCH).eval()
    model.load_checkpoint(args.checkpoint, strict=True)
    model = model.to("cuda")

    for p in sorted(glob.glob(args.inputs)):
        check_pause("before " + Path(p).stem)
        if done(out / f"{Path(p).stem}.npz"):
            continue
        seq = tapvid_npz.load(p, args.num_frames)
        idx, uv = tapvid_npz.first_frame_queries(seq)
        if len(idx) == 0:
            print(json.dumps({"seq": seq.name, "skipped": "no frame-0 visible queries"}), flush=True)
            continue
        imgs, (th, tw) = preprocess(seq.video)
        h0, w0 = seq.video.shape[1:3]
        T_full = imgs.shape[0]
        keep = (np.unique(np.linspace(0, T_full - 1, args.uniform).round().astype(int)) if args.uniform > 0
                else np.arange(0, T_full, args.stride))
        uvn = torch.from_numpy(uv * [tw / w0, th / h0] / [tw - 1, th - 1]).float().clamp(0, 1).cuda()

        def encode(frames):
            with torch.inference_mode():
                pred = model(imgs[frames].cuda(), query_uv=uvn)
                T = len(frames)
                traj = torch.empty(T, len(idx), 3)
                traj[0] = pred["global_points"][0, 0].float().cpu()  # self-pair (0, 0)
                for k, (s_, t_) in enumerate(pred["pair_idx"]):
                    if s_ == 0 and t_ > 0:
                        traj[t_] = pred["warp3d"][0, k].float().cpu()
                w2c = np.tile(np.eye(4), (T, 1, 1))
                w2c[:, :3, :] = pred["extrinsic"][0].double().cpu().numpy()
                return traj.numpy(), w2c

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.time()
        extra = {}
        if args.adaptive:  # T17: pass 1 uniform-(rho K), then the K frames by motion (ff3d.methods.adaptive)
            rho, stat = adaptive.parse(args.adaptive)
            keep1 = adaptive.uniform_frames(T_full, round(rho * args.uniform))
            traj1, _ = encode(keep1)
            keep, motion = adaptive.adaptive_frames(T_full, args.uniform, rho, stat, traj1, keep1)
            torch.cuda.synchronize()
            extra = {"pass1_seconds": time.time() - t0, "pass1_frames": keep1, "segment_motion": motion}
        if args.multigrid > 1:  # T23: interleaved grids, merged on the union of their frames
            gs = multigrid.grids(T_full, args.uniform, args.multigrid)
            outs = [encode(g) for g in gs]
            keep, traj, c2w, scales = multigrid.merge(gs, [o[0] for o in outs], [np.linalg.inv(o[1]) for o in outs])
            w2c = np.linalg.inv(c2w)
            extra["grid_scales"] = scales
        else:
            traj, w2c = encode(keep)
        T = len(keep)
        torch.cuda.synchronize()
        dt = time.time() - t0
        if len(keep) < T_full:  # linear interpolation in time to every frame; frames after the last kept one are held
            full = np.empty((T_full,) + traj.shape[1:], np.float32)
            for c in range(3):
                for i in range(traj.shape[1]):
                    full[:, i, c] = np.interp(np.arange(T_full), keep, traj[:, i, c])
            traj, T = full, T_full
        if args.save_cams:
            c2w = np.linalg.inv(w2c)
            if len(keep) < T_full:
                c2w = interp_c2w(c2w, keep, T_full)
            extra["w2c_pred"] = np.linalg.inv(c2w)
        save_npz_atomic(out / f"{seq.name}.npz", query_idx=idx, traj=traj.astype(np.float32),
                            seconds=dt, peak_mem_gb=torch.cuda.max_memory_allocated() / 2**30, num_frames=T, encoded_frames=keep, **extra)
        print(json.dumps({"seq": seq.name, "T": T, "N": len(idx), "sec": round(dt, 2)}), flush=True)


if __name__ == "__main__":
    main()
