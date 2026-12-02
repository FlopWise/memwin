"""Run keyframe re-anchoring (ff3d/methods/reanchor.py) with UniQuery4R on TAPVid-format sequences.

Runs inside third_party/uniquery4r/.venv. Output format matches the baseline runners, so ff3d.eval.score_tracks
and analyze_tracks score it with the same code.
Usage: python -m ff3d.methods.run_reanchor --inputs '<glob>' --num-frames 1000 --policy verify --L 32 --tau 0.1 --out <dir>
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

from ff3d.utils.runctl import cap_gpu_memory, check_pause, done, save_npz_atomic  # noqa: E402
from ff3d.data import tapvid_npz  # noqa: E402
from ff3d.methods.reanchor import track  # noqa: E402


def load_backbone(args):
    """Returns make_adapter(seq) -> (adapter, query pixels in the adapter's pixel convention)."""
    if args.backbone == "uniquery4r":
        sys.path.insert(0, str(ROOT / "third_party" / "uniquery4r"))
        from ff3d.baselines.uniquery4r_runner import PATCH, preprocess
        from ff3d.methods.reanchor import UniQuery4RAdapter
        from uniquery4r.models.uniquery4r import UniQuery4R
        model = UniQuery4R(patch_size=PATCH).eval()
        model.load_checkpoint(args.checkpoint or os.path.join(os.environ.get("FF3D_CKPT", "checkpoints"), "uniquery4r", "uniquery4r.pth"), strict=True)
        model = model.cuda()

        def make(seq, uv):
            imgs, (th, tw) = preprocess(seq.video)
            h0, w0 = seq.video.shape[1:3]
            return UniQuery4RAdapter(model, imgs), uv * [tw / w0, th / h0]
        return make
    if args.backbone == "opend4rt":
        from ff3d.methods.opend4rt_adapter import OpenD4RTAdapter
        import eval_track3d_in_worldtrack as ev
        from src.core import load_checkpoint, load_yaml_config
        from src.model import build_model
        ckpt_dir = Path(args.checkpoint or os.path.join(os.environ.get("FF3D_CKPT", "checkpoints"), "opend4rt", "OpenD4RT_32CLIP_9Dataset_NoAUG"))
        cfg = load_yaml_config(str(ckpt_dir / "model.yaml"))
        model = build_model(cfg["model"]).eval()
        model.load_state_dict(ev._unwrap_state_dict(load_checkpoint(ckpt_dir / "opend4rt.ckpt", map_location="cpu")), strict=False)
        model = model.cuda().eval()
        hw = [int(x) for x in cfg.get_path("model.input.image_size", [256, 256])]
        return lambda seq, uv: (OpenD4RTAdapter(model, seq.video, hw, cams=args.save_cams), uv)
    if args.backbone == "arc4rc":
        assert args.policy == "fixed", "4RC adapter supports the fixed policy only"
        from ff3d.baselines.arc4rc_runner import Arc4RCAdapter, load_model, query_pixels
        model = load_model(args.checkpoint or "Luo-Yihang/4RC")

        def make(seq, uv):
            ad = Arc4RCAdapter(model, seq.video)
            return ad, query_pixels(uv, seq.video.shape[1:3], (ad.w, ad.h))
        return make
    raise ValueError(args.backbone)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-frames", type=int, default=None)
    ap.add_argument("--policy", default="verify", choices=["fixed", "naive", "verify"])
    ap.add_argument("--L", type=int, default=32)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--max-groups", type=int, default=4)
    ap.add_argument("--mem", type=int, default=0, help="memory keyframes added as context views per window")
    ap.add_argument("--mem-mode", default="spread", choices=["spread", "recent", "global"],
                    help="memory keyframe selection (recent = ablation; global = E07: spread over the whole video)")
    ap.add_argument("--no-register", action="store_true",
                    help="T31 ablation: keep every window at its own predicted scale (no registration through the anchor)")
    ap.add_argument("--save-cams", action="store_true",
                    help="T14: also save w2c_pred (T, 4, 4), the windows' cameras composed with their registration")
    ap.add_argument("--backbone", default="uniquery4r", choices=["uniquery4r", "opend4rt", "arc4rc"])
    ap.add_argument("--checkpoint", default=None, help="backbone weights (file for UniQuery4R, ckpt dir for OpenD4RT, HF id for 4RC)")
    args = ap.parse_args()
    torch.manual_seed(0)
    cap_gpu_memory()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    make = load_backbone(args)

    for p in sorted(glob.glob(args.inputs)):
        check_pause("before " + Path(p).stem)
        if done(out / f"{Path(p).stem}.npz"):
            continue
        seq = tapvid_npz.load(p, args.num_frames)
        idx, uv = tapvid_npz.first_frame_queries(seq)
        if len(idx) == 0:
            print(json.dumps({"seq": seq.name, "skipped": "no frame-0 visible queries"}), flush=True)
            continue
        adapter, qpx = make(seq, uv)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.time()
        traj, stats = track(adapter, len(seq.video), qpx, L=args.L, policy=args.policy,
                            tau=args.tau, max_groups=args.max_groups, mem=args.mem,
                            mem_mode=args.mem_mode, want_cams=args.save_cams,
                            register=not args.no_register)
        extra = {"w2c_pred": np.linalg.inv(stats.pop("c2w"))} if args.save_cams else {}
        torch.cuda.synchronize()
        dt = time.time() - t0
        save_npz_atomic(out / f"{seq.name}.npz", query_idx=idx, traj=traj.astype(np.float32), seconds=dt,
                            peak_mem_gb=torch.cuda.max_memory_allocated() / 2**30, num_frames=len(seq.video),
                            stats=json.dumps(stats), **extra)
        print(json.dumps({"seq": seq.name, "T": len(seq.video), "N": len(idx), "sec": round(dt, 1), **stats}), flush=True)


if __name__ == "__main__":
    main()
