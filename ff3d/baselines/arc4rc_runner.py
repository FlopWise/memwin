"""Run 4RC (third_party/arc4rc, pinned) on TAPVid-format sequences and save track predictions.

Runs inside third_party/arc4rc/.venv. Follows the released sparse-tracking evaluator (eval/track/track_eval.py):
frames go through its own `_prepare_views_from_pil_list` (long side `--size` 512, sides cut to multiples of 14, no
crop), the whole clip is encoded in one pass with the query view = frame 0 (`track_query_idx` default), the model
returns a dense track map per frame (position at time t of every frame-0 pixel), and each query reads the map at its
frame-0 pixel scaled to the model resolution and truncated to int, as the evaluator does. fp32 as in the evaluator;
no OOM fallback to a smaller size (an OOM is reported as such). Coordinates: 4RC's world = frame-0 camera.

Usage: python -m ff3d.baselines.arc4rc_runner --inputs '<glob>' --num-frames 64 --out <dir> [--uniform K]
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
sys.path.insert(0, str(ROOT / "third_party" / "arc4rc"))
sys.path.insert(0, str(ROOT / "third_party" / "arc4rc" / "eval" / "track"))

from ff3d.utils.runctl import cap_gpu_memory, check_pause, done, save_npz_atomic  # noqa: E402
from ff3d.data import tapvid_npz  # noqa: E402
from arc.dust3r.utils.device import collate_with_cat  # noqa: E402
from arc.models.arc.arc import Arc  # noqa: E402
from track_eval import _prepare_views_from_pil_list  # noqa: E402

PATCH = 14


def load_model(checkpoint: str = "Luo-Yihang/4RC"):
    return Arc.from_pretrained(checkpoint).cuda().eval()


def prepare(video: np.ndarray, size: int = 512):
    """Model-resolution views of all frames (CPU) and the model image size (w, h)."""
    views = _prepare_views_from_pil_list([Image.fromarray(f) for f in video], size=size, patch_size=PATCH,
                                         crop=False, square_ok=True)
    return views, tuple(int(x) for x in views[0]["img"].shape[-2:][::-1])


@torch.no_grad()
def run_views(model, views: list[dict], frame_ids, px: np.ndarray):
    """Encode views[frame_ids] (frame_ids[0] = query view) and read the dense tracks at integer pixels px (Q, 2).
    Returns X (V, Q, 3) in the query view's camera frame and c2w (V, 4, 4)."""
    sel = [dict(views[i], idx=k, instance=str(k)) for k, i in enumerate(frame_ids)]
    batch = collate_with_cat([tuple(sel)])
    for v in batch:
        for name in ("img",):
            v[name] = v[name].cuda(non_blocking=True)
    preds = model(batch, inference_track=True)
    xs, ys = torch.from_numpy(px[:, 0]).cuda(), torch.from_numpy(px[:, 1]).cuda()
    X = torch.stack([p["track"][0][ys, xs] for p in preds]).double().cpu().numpy()
    c2w = torch.stack([p["extrinsic"][0] if p["extrinsic"].ndim == 3 else p["extrinsic"] for p in preds])
    return X, c2w.double().cpu().numpy()


def query_pixels(uv: np.ndarray, hw0, wh_model) -> np.ndarray:
    """Original-resolution query uv -> integer model pixels (scale, then truncate, as the 4RC evaluator)."""
    h0, w0 = hw0
    px = (uv * np.array(wh_model) / np.array([w0, h0])).astype(int)
    return np.clip(px, 0, np.array(wh_model) - 1)


class Arc4RCAdapter:
    """Window wrapper adapter for ff3d/methods/reanchor.py (fixed-anchor policy only): `run(frame_ids, query_px)` encodes
    one window with frame_ids[0] as the query view; query_px are integer model pixels (from query_pixels). Predicted
    pixels are not produced (NaN), so re-anchoring policies are not supported."""

    def __init__(self, model, video: np.ndarray, size: int = 512):
        self.model = model
        self.views, (self.w, self.h) = prepare(video, size)

    def run(self, frame_ids, query_px, want_feat=False):
        from ff3d.methods.reanchor import WindowOut
        assert not want_feat
        X, c2w = run_views(self.model, self.views, list(frame_ids), np.asarray(query_px).astype(int))
        return WindowOut(X, np.full(X.shape[:2] + (2,), np.nan), c2w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-frames", type=int, default=None)
    ap.add_argument("--checkpoint", default="Luo-Yihang/4RC")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--uniform", type=int, default=0,
                    help="if > 0: encode only this many frames evenly spaced over the clip (first and last included) and "
                         "interpolate tracks linearly in time (as uniquery4r_runner --uniform)")
    args = ap.parse_args()
    torch.manual_seed(0)
    cap_gpu_memory()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(args.checkpoint)

    for p in sorted(glob.glob(args.inputs)):
        check_pause("before " + Path(p).stem)
        if done(out / f"{Path(p).stem}.npz"):
            continue
        seq = tapvid_npz.load(p, args.num_frames)
        idx, uv = tapvid_npz.first_frame_queries(seq)
        if len(idx) == 0:
            print(json.dumps({"seq": seq.name, "skipped": "no frame-0 visible queries"}), flush=True)
            continue
        views, wh = prepare(seq.video, args.size)
        px = query_pixels(uv, seq.video.shape[1:3], wh)
        T_full = len(views)
        keep = (np.unique(np.linspace(0, T_full - 1, args.uniform).round().astype(int)) if args.uniform > 0
                else np.arange(T_full))
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.time()
        try:
            traj, _ = run_views(model, views, keep.tolist(), px)
        except torch.cuda.OutOfMemoryError:
            print(json.dumps({"seq": seq.name, "T": T_full, "oom": True,
                              "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30}), flush=True)
            torch.cuda.empty_cache()
            continue
        torch.cuda.synchronize()
        dt = time.time() - t0
        T = len(keep)
        if T < T_full:  # linear interpolation in time to every frame
            full = np.empty((T_full,) + traj.shape[1:], np.float32)
            for c in range(3):
                for i in range(traj.shape[1]):
                    full[:, i, c] = np.interp(np.arange(T_full), keep, traj[:, i, c])
            traj, T = full, T_full
        save_npz_atomic(out / f"{seq.name}.npz", query_idx=idx, traj=traj.astype(np.float32),
                        seconds=dt, peak_mem_gb=torch.cuda.max_memory_allocated() / 2**30, num_frames=T)
        print(json.dumps({"seq": seq.name, "T": T, "N": len(idx), "sec": round(dt, 2),
                          "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}), flush=True)


if __name__ == "__main__":
    main()
