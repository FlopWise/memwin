"""Run OpenD4RT (third_party/opend4rt, pinned) on WorldTrack with its own evaluator functions.

Runs inside third_party/opend4rt/.venv. For each sequence it uses OpenD4RT's loader, inference and metric
code unchanged, saves the raw predictions (so ff3d.eval.score_tracks can re-score them) and the official
per-sequence metrics (so our scorer can be checked against theirs on identical predictions).

Usage:
  python -m ff3d.baselines.opend4rt_runner --ckpt-dir checkpoints/opend4rt/OpenD4RT_32CLIP_9Dataset_NoAUG \
      --inputs 'data/worldtrack/worldtrack_release/po_mini/*.npz' --num-frames 64 --out runs/<run>/pred/po_mini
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
sys.path.insert(0, str(ROOT / "third_party" / "opend4rt"))

from ff3d.utils.runctl import check_pause, done, save_npz_atomic  # noqa: E402
from ff3d.utils.cams import interp_c2w  # noqa: E402
from ff3d.methods import adaptive, multigrid  # noqa: E402
import eval_track3d_in_worldtrack as ev  # noqa: E402
from src.core import load_checkpoint, load_yaml_config, seed_everything  # noqa: E402
from src.model import build_model  # noqa: E402


def cameras(model, video_model_rgb, aspect_ratio, chunk):
    """Camera of every frame of `video_model_rgb` in the frame-0 camera, with the clips the official inference uses:
    the whole clip when it fits the model, else frame t's anchor clip (`_make_anchor_clip_indices`, anchor 0)."""
    from infer_track_3d import _make_anchor_clip_indices
    from src.eval.tasks import _encode_model_memory, _model_clip_frames
    from ff3d.methods.opend4rt_adapter import opend4rt_cameras
    T, cf = len(video_model_rgb), _model_clip_frames(model)
    vt = torch.from_numpy(video_model_rgb).cuda().float().permute(0, 3, 1, 2).unsqueeze(0) / 255.0
    aspect = torch.tensor([[aspect_ratio]], dtype=torch.float32).cuda()
    groups = {}
    for t in range(T):
        ci = np.arange(T) if T <= cf else _make_anchor_clip_indices(num_frames=T, clip_frames=cf, target_idx=t, source_idx=0)
        groups.setdefault(tuple(int(v) for v in ci), []).append(t)
    c2w, sig = np.full((T, 4, 4), np.nan), np.full(T, np.nan)
    with torch.no_grad():
        for ci, ts in groups.items():
            ci = np.asarray(ci)
            clip = vt[:, ci]
            mem = _encode_model_memory(model=model, video_b=clip, aspect_b=aspect)
            loc = [int(np.flatnonzero(ci == t)[0]) for t in ts]
            c, sg = opend4rt_cameras(model, clip, aspect, mem, loc, int(np.flatnonzero(ci == 0)[0]), chunk)
            c2w[ts], sig[ts] = c, sg
    return c2w, sig


def context_predict(model, video_model_rgb, aspect_ratio, query_uv_norm, keep, rule, chunk):
    """T29: the prediction at each frame t of `keep` from its own 32-frame clip under the context `rule`
    (ff3d.methods.context_clips; `official` = OpenD4RT's anchor clip of t). Returns, per kept frame, the frame-0-camera
    prediction at t and at frame 0 (the latter for the scale-aligned variant), and the clips."""
    from infer_track_3d import _make_anchor_clip_indices, _run_clip_queries_for_target_indices
    from src.eval.tasks import _encode_model_memory
    from ff3d.methods import context_clips
    T, N = len(video_model_rgb), len(query_uv_norm)
    vt = torch.from_numpy(video_model_rgb).cuda().float().permute(0, 3, 1, 2).unsqueeze(0) / 255.0
    aspect = torch.tensor([[aspect_ratio]], dtype=torch.float32).cuda()
    groups, clips = {}, []
    for i, t in enumerate(int(v) for v in keep):
        ci = (_make_anchor_clip_indices(num_frames=T, clip_frames=32, target_idx=t, source_idx=0) if rule == "official"
              else context_clips.clip(rule, T, t, keep))
        assert len(ci) == 32 and ci[0] == 0 and t in ci
        clips.append(np.asarray(ci, int))
        groups.setdefault(tuple(int(v) for v in ci), []).append((i, t))
    at_t, at_0 = np.full((len(keep), N, 3), np.nan), np.full((len(keep), N, 3), np.nan)
    with torch.no_grad():
        for ci, members in groups.items():
            ci = np.asarray(ci)
            clip = vt[:, ci]
            mem = _encode_model_memory(model=model, video_b=clip, aspect_b=aspect)
            loc = [int(np.flatnonzero(ci == t)[0]) for _, t in members]
            _, pr = _run_clip_queries_for_target_indices(
                model=model, video_clip=clip, aspect_ratio=aspect, memory=mem, query_uv_norm=query_uv_norm,
                query_src_indices=np.zeros(N, np.int64), local_target_indices=np.asarray(loc + [0], np.int64),
                query_chunk_size=chunk)
            x = np.asarray(pr["xyz_3d"], np.float64)            # (N, len(loc) + 1, 3)
            for j, (i, _) in enumerate(members):
                at_t[i], at_0[i] = x[:, j], x[:, -1]
    return at_t, at_0, np.stack(clips)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-frames", type=int, default=64)
    ap.add_argument("--query-chunk-size", type=int, default=4096)
    ap.add_argument("--uniform", type=int, default=0,
                    help="if > 0: encode only this many frames evenly spaced over the clip (frame 0 and the last frame "
                         "included) as one clip, and interpolate tracks linearly in time (memory-matched baseline)")
    ap.add_argument("--adaptive", default="",
                    help="T17: 'rho:stat' (stat mean | p90): two-pass motion-adaptive choice of the --uniform K frames")
    ap.add_argument("--multigrid", type=int, default=1,
                    help="T23: M interleaved uniform grids of --uniform K frames, one encoding each, merged by "
                         "ff3d.methods.multigrid (1 = uniform-K)")
    ap.add_argument("--save-cams", action="store_true",
                    help="T14: also save w2c_pred (T, 4, 4): each encoded frame's camera from its own clip "
                         "(ff3d.methods.opend4rt_adapter.opend4rt_cameras), interpolated to frames not encoded; and "
                         "traj_local, the model's own per-frame-camera tracks of the encoded frames (descriptive)")
    ap.add_argument("--context", default="",
                    help="T29: predict each of the --uniform K frames from its own clip under this context rule "
                         "(official | spread | shifted | strided; ff3d.methods.context_clips), interpolate as uniform-K")
    args = ap.parse_args()
    assert not args.context or (args.uniform == 32 and not args.adaptive and args.multigrid == 1 and not args.save_cams)

    ckpt_dir = Path(args.ckpt_dir)
    cfg = load_yaml_config(str(ckpt_dir / "model.yaml"))
    seed_everything(int(cfg.get_path("experiment.seed", 42)), deterministic=True)
    model = build_model(cfg["model"]).eval()
    res = model.load_state_dict(ev._unwrap_state_dict(load_checkpoint(ckpt_dir / "opend4rt.ckpt", map_location="cpu")), strict=False)
    print(f"missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}", flush=True)
    model.to("cuda").eval()
    mh, mw = [int(x) for x in cfg.get_path("model.input.image_size", [256, 256])]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    official = {}
    for p in sorted(glob.glob(args.inputs)):
        check_pause("before " + Path(p).stem)
        if done(out / f"{Path(p).stem}.npz"):
            continue
        s = ev.load_worldtrack_sequence(Path(p), num_frames=args.num_frames)
        h, w = s["video_rgb"].shape[1:3]
        vis0 = np.asarray(s["visibility"][0], bool)
        uv = np.asarray(s["tracks_uv"][0, vis0], np.float64)
        d0 = np.asarray(s["tracks_xyz_cam"][0, vis0, 2], np.float64)
        finite = np.isfinite(uv).all(-1) & np.isfinite(d0) & (np.abs(d0) > 1e-8)
        idx = np.nonzero(vis0)[0][finite]
        if len(idx) == 0:  # the official evaluator's main loop skips these (its metric fn would return APD 0)
            print(json.dumps({"seq": s["video_name"], "skipped": "no frame-0 visible queries"}), flush=True)
            continue
        T_full = len(s["video_rgb"])
        keep = (np.unique(np.linspace(0, T_full - 1, args.uniform).round().astype(int)) if args.uniform > 0
                else np.arange(T_full))
        uvn = uv[finite].astype(np.float32)
        uvn[:, 0] /= max(w - 1, 1)
        uvn[:, 1] /= max(h - 1, 1)
        def infer(frames):
            return ev._infer_tracks(model=model, video_model_rgb=ev._resize_video(s["video_rgb"][frames], image_hw=(mh, mw)),
                                    native_aspect_ratio=w / max(h, 1), query_uv_norm=np.clip(uvn, 0, 1),
                                    query_chunk_size=args.query_chunk_size)

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.time()
        extra = {}
        if args.adaptive:  # T17: pass 1 uniform-(rho K), then the K frames by motion (ff3d.methods.adaptive)
            rho, stat = adaptive.parse(args.adaptive)
            keep1 = adaptive.uniform_frames(T_full, round(rho * args.uniform))
            traj1 = np.asarray(infer(keep1)["tracks_xyz_ref0"], np.float64).transpose(1, 0, 2)
            keep, motion = adaptive.adaptive_frames(T_full, args.uniform, rho, stat, traj1, keep1)
            torch.cuda.synchronize()
            extra = {"pass1_seconds": time.time() - t0, "pass1_frames": keep1, "segment_motion": motion}
        cam = lambda fr: cameras(model, ev._resize_video(s["video_rgb"][fr], image_hw=(mh, mw)), w / max(h, 1),  # noqa: E731
                                 args.query_chunk_size)
        if args.context:  # T29: one clip per kept frame under the context rule
            at_t, at_0, clips = context_predict(model, ev._resize_video(s["video_rgb"], image_hw=(mh, mw)), w / max(h, 1),
                                                np.clip(uvn, 0, 1), keep, args.context, args.query_chunk_size)
            torch.cuda.synchronize()
            dt = time.time() - t0
            traj = at_t
            extra = {"traj_keep": at_t.astype(np.float32), "frame0_pred": at_0.astype(np.float32), "clips": clips,
                     "context": args.context}
        elif args.multigrid > 1:  # T23: interleaved grids, merged on the union of their frames
            gs = multigrid.grids(T_full, args.uniform, args.multigrid)
            trajs = [np.asarray(infer(g)["tracks_xyz_ref0"], np.float64).transpose(1, 0, 2) for g in gs]
            torch.cuda.synchronize()
            dt = time.time() - t0
            c2ws = [cam(g)[0] for g in gs] if args.save_cams else None   # after the timed inference
            keep, traj, c2w, scales = multigrid.merge(gs, trajs, c2ws)
            extra["grid_scales"] = scales
            if args.save_cams:
                extra.update({"w2c_pred": np.linalg.inv(interp_c2w(c2w, keep, T_full)), "cam_frames": keep})
        else:
            pred = infer(keep)
            torch.cuda.synchronize()
            dt = time.time() - t0
            traj = np.asarray(pred["tracks_xyz_ref0"], np.float64).transpose(1, 0, 2)  # (T_kept, N, 3)
        if args.save_cams and args.multigrid == 1:  # after the timed inference; the official outputs above are untouched
            c2w, sig = cam(keep)
            if len(keep) < T_full:
                c2w = interp_c2w(c2w, keep, T_full)
            extra.update({"w2c_pred": np.linalg.inv(c2w), "cam_sigma": sig, "cam_frames": keep,
                          "traj_local": np.asarray(pred["tracks_xyz_local"], np.float32).transpose(1, 0, 2)})
        if len(keep) < T_full:  # linear interpolation in time to every frame
            full = np.empty((T_full,) + traj.shape[1:])
            for c in range(3):
                for i in range(traj.shape[1]):
                    full[:, i, c] = np.interp(np.arange(T_full), keep, traj[:, i, c])
            traj = full
        gt = np.asarray(s["tracks_xyz_world"][:, idx], np.float64)
        m = ev._metrics_for_sequence(gt_tracks_world=gt, pred_tracks_ref0=traj, compute_dyn=True)
        official[s["video_name"]] = {k: m[k] for k in ("avg_pts_global", "epe_global", "avg_pts_global_dyn", "epe_global_dyn", "num_queries")}
        save_npz_atomic(out / f"{s['video_name']}.npz", query_idx=idx, traj=traj.astype(np.float32),
                            seconds=dt, peak_mem_gb=torch.cuda.max_memory_allocated() / 2**30, num_frames=len(traj),
                            official=json.dumps(official[s["video_name"]]), encoded_frames=keep, **extra)
        print(json.dumps({"seq": s["video_name"], **official[s["video_name"]], "sec": round(dt, 2)}), flush=True)

    official = {f.stem: json.loads(str(np.load(f)["official"])) for f in sorted(out.glob("*.npz")) if "official" in np.load(f).files}
    agg = {k: float(np.mean([v[k] for v in official.values() if np.isfinite(v[k])])) for k in ("avg_pts_global", "epe_global", "avg_pts_global_dyn", "epe_global_dyn")}
    agg["num_queries"] = int(sum(v["num_queries"] for v in official.values()))
    (out / "official_metrics.json").write_text(json.dumps({"summary": agg, "per_sequence": official}, indent=1))
    print("OFFICIAL", json.dumps(agg))


if __name__ == "__main__":
    main()
