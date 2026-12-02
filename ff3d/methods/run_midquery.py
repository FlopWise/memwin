"""T07-B: queries from the middle frame s = T // 2, tracked over the whole clip (forward and backward).

Evaluation is in frame s's camera: GT tracks_ref0 (frame-0 camera = world) are mapped with w2c[s]; one global
median-norm scale per sequence (protocol), APD / EPE / survival; per-sequence metrics written like score_tracks.
Strategies (--strategy):
  whole    (UniQuery4R) one encoding of all frames, frame s as view 0
  uniform  K evenly spaced frames + frame s (UniQuery4R: s as view 0; OpenD4RT: temporal order, source = s), tracks
           linearly interpolated in time
  memwin   memory windows run forward on frames s..T-1 and backward on frames s..0 (time-reversed sub-video), each with
           frame s as the anchor; the backward run is scaled to the forward one by the queries' depths at frame s
Usage: python -m ff3d.methods.run_midquery --backbone uniquery4r --strategy uniform --K 64 --inputs '<glob>' \
           --num-frames 1000 --set po_test1000 --out <run dir>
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

from ff3d.data import tapvid_npz  # noqa: E402
from ff3d.methods.reanchor import track  # noqa: E402
from ff3d.metrics.track3d import track_metrics  # noqa: E402
from ff3d.utils.runctl import check_pause, done, save_npz_atomic  # noqa: E402


def mid_queries(seq, s):
    """Tracks visible and in front of the camera at frame s, with their pixel there (original resolution)."""
    X = seq.tracks_cam[s]
    ok = seq.visibility[s] & np.isfinite(X).all(1) & (X[:, 2] > 1e-6)
    idx = np.nonzero(ok)[0]
    p = (seq.K_t[s] @ X[idx].T).T
    uv = p[:, :2] / p[:, 2:3]
    h, w = seq.video.shape[1:3]
    inside = (uv[:, 0] >= 0) & (uv[:, 0] <= w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= h - 1)
    return idx[inside], uv[inside]


def gt_in_frame(seq, idx, s):
    g = seq.tracks_ref0[:, idx]
    return g @ seq.w2c[s, :3, :3].T + seq.w2c[s, :3, 3]


def interp_time(traj_k, times, T):
    out = np.empty((T,) + traj_k.shape[1:])
    for i in range(traj_k.shape[1]):
        for c in range(3):
            out[:, i, c] = np.interp(np.arange(T), times, traj_k[:, i, c])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, choices=["uniquery4r", "opend4rt"])
    ap.add_argument("--strategy", required=True, choices=["whole", "uniform", "memwin"])
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--L", type=int, default=32)
    ap.add_argument("--mem", type=int, default=8)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--num-frames", type=int, required=True)
    ap.add_argument("--set", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.manual_seed(0)
    out = Path(args.out)
    (out / "pred" / args.set).mkdir(parents=True, exist_ok=True)

    if args.backbone == "uniquery4r":
        from ff3d.baselines.uniquery4r_runner import PATCH, preprocess
        from ff3d.methods.reanchor import UniQuery4RAdapter
        from uniquery4r.models.uniquery4r import UniQuery4R
        model = UniQuery4R(patch_size=PATCH).eval()
        model.load_checkpoint(os.path.join(os.environ.get("FF3D_CKPT", "checkpoints"), "uniquery4r", "uniquery4r.pth"),
                              strict=True)
        model = model.cuda()

        def adapter(seq, frames):  # frames: real frame indices in local order
            imgs, (th, tw) = preprocess(seq.video[frames])
            return UniQuery4RAdapter(model, imgs), np.array([tw / seq.video.shape[2], th / seq.video.shape[1]])
    else:
        from ff3d.methods.opend4rt_adapter import OpenD4RTAdapter
        import eval_track3d_in_worldtrack as ev
        from src.core import load_checkpoint, load_yaml_config
        from src.model import build_model
        ckpt_dir = Path(os.environ.get("FF3D_CKPT", "checkpoints")) / "opend4rt" / "OpenD4RT_32CLIP_9Dataset_NoAUG"
        cfg = load_yaml_config(str(ckpt_dir / "model.yaml"))
        model = build_model(cfg["model"]).eval()
        model.load_state_dict(ev._unwrap_state_dict(load_checkpoint(ckpt_dir / "opend4rt.ckpt", map_location="cpu")),
                              strict=False)
        model = model.cuda().eval()
        hw = [int(x) for x in cfg.get_path("model.input.image_size", [256, 256])]

        def adapter(seq, frames):
            return OpenD4RTAdapter(model, seq.video[frames], hw, times=np.asarray(frames)), np.array([1.0, 1.0])

    per = {}
    for p in sorted(glob.glob(args.inputs)):
        check_pause("before " + Path(p).stem)
        name = Path(p).stem
        seq = tapvid_npz.load(p, args.num_frames)
        T = len(seq.video)
        s = T // 2
        idx, uv = mid_queries(seq, s)
        if len(idx) == 0:
            print(json.dumps({"seq": name, "skipped": "no queries visible at frame s"}), flush=True)
            continue
        pf = out / "pred" / args.set / f"{name}.npz"
        if not done(pf):
            torch.cuda.empty_cache()  # long whole-clip encodings fragment the cache across clips
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.time()
            if args.strategy == "whole":
                frames = [s] + [t for t in range(T) if t != s]
                ad, f = adapter(seq, frames)
                o = ad.run(list(range(T)), uv * f)
                traj = np.empty((T, len(idx), 3))
                traj[frames] = o.X
            elif args.strategy == "uniform":
                keep = sorted(set(np.linspace(0, T - 1, args.K).round().astype(int).tolist()) | {s})
                frames = [s] + [t for t in keep if t != s]
                ad, f = adapter(seq, frames)
                o = ad.run(list(range(len(frames))), uv * f)
                order = np.argsort(frames)
                traj = interp_time(o.X[order], np.asarray(frames)[order], T)
            else:
                fwd, bwd = list(range(s, T)), list(range(s, -1, -1))
                ad_f, f = adapter(seq, fwd)
                tr_f, _ = track(ad_f, len(fwd), uv * f, L=args.L, policy="fixed", mem=args.mem)
                ad_b, _ = adapter(seq, bwd)
                tr_b, _ = track(ad_b, len(bwd), uv * f, L=args.L, policy="fixed", mem=args.mem)
                zf, zb = tr_f[0, :, 2], tr_b[0, :, 2]
                ok = np.isfinite(zf) & np.isfinite(zb) & (zf > 1e-6) & (zb > 1e-6)
                tr_b = tr_b * (float(np.median(zf[ok] / zb[ok])) if ok.any() else 1.0)
                traj = np.empty((T, len(idx), 3))
                traj[s:] = tr_f
                traj[:s + 1] = tr_b[::-1]
                traj[s] = tr_f[0]
            torch.cuda.synchronize()
            save_npz_atomic(pf, traj=traj.astype(np.float32), query_idx=idx, s=s, seconds=time.time() - t0,
                            peak_mem_gb=torch.cuda.max_memory_allocated() / 2**30)
        pr = np.load(pf)
        gt = gt_in_frame(seq, pr["query_idx"], int(pr["s"]))
        pred = pr["traj"].astype(np.float64)
        valid = np.isfinite(gt).all(-1) & np.isfinite(pred).all(-1)
        r = {"all": track_metrics(np.nan_to_num(pred), np.nan_to_num(gt), valid)}
        dyn = np.nansum(np.linalg.norm(np.diff(gt, axis=0), axis=-1), axis=0) > 0.01
        if dyn.any():
            r["dyn"] = track_metrics(np.nan_to_num(pred[:, dyn]), np.nan_to_num(gt[:, dyn]), valid[:, dyn])
        r["seconds"], r["peak_mem_gb"], r["n_queries"] = float(pr["seconds"]), float(pr["peak_mem_gb"]), int(len(idx))
        per[name] = r
        print(json.dumps({"seq": name, "s": int(pr["s"]), "N": int(len(idx)), "APD": round(r["all"]["APD"], 4),
                          "sec": round(r["seconds"], 1)}), flush=True)
    mean = lambda k, part="all": float(np.mean([v[part][k] for v in per.values() if part in v]))
    summ = {"num_sequences": len(per), "APD": mean("APD"), "EPE": mean("EPE"), "Survival": mean("Survival"),
            "APD_dyn": mean("APD", "dyn"), "mean_seconds": float(np.mean([v["seconds"] for v in per.values()])),
            "max_peak_mem_gb": float(max(v["peak_mem_gb"] for v in per.values()))}
    (out / f"metrics_{args.set}.json").write_text(json.dumps({"summary": summ, "per_sequence": per}, indent=1))
    print("SUMMARY", json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
