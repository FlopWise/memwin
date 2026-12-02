"""T15 (c) re-query oracle for Point4D chunk-and-chain (its pre-registration). Uses ground truth; an upper
bound, not a method.

Same loop as point4d.inference.longtrack.track_long_video (geometry output dropped), except at each hand-over k -> k+1:
the queries of chunk k+1 are re-initialised from the ground truth instead of chunk k's prediction. The ground-truth
3D position at the hand-over frame h is mapped into Point4D's global frame with the inverse of the Umeyama Sim(3) fitted
from chunk k's global predictions to the ground truth (the (b) oracle), then into chunk k+1's frame with the chained
Sim(3) as usual; the pixel is the ground-truth projection at frame h in model pixels. Queries without a finite ground
truth / not in front of the camera at h keep the predicted hand-over. Runs in third_party/point4d/.venv.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from ff3d.metrics.pose import umeyama
from point4d.inference.geometry import alignment_grid, project_to_uv, unproject_uv
from point4d.inference.longtrack import (_alignment_points, _build_queries, _chunk_sim3, _decode, _encode_chunk)
from point4d.inference.sim3 import apply_sim3, compose_sim3, invert_sim3


@torch.no_grad()
def track_long_video_requery(model, images, query_uv, cfg, gt_ref0, gt_cam, gt_uv, device):
    """gt_ref0, gt_cam: (T, N, 3) ground truth in frame-0 / per-frame camera coords (NaN where unknown);
    gt_uv: (T, N, 2) ground-truth pixels at the model resolution. Returns traj, conf, n_requeried per hand-over."""
    images = np.asarray(images)
    T, N = len(images), len(query_uv)
    stride = cfg.chunk_size - cfg.overlap
    n_chunks = math.ceil((T - cfg.chunk_size) / stride) + 1 if T > cfg.chunk_size else 1
    chunks = [list(range(k * stride, min(k * stride + cfg.chunk_size, T))) for k in range(n_chunks)]
    grid = alignment_grid(*cfg.image_hw, cfg.n_align_points)
    H, W = cfg.image_hw

    traj = np.full((T, N, 3), np.nan, dtype=np.float32)
    conf = np.full((T, N), np.nan, dtype=np.float32)
    cache = _encode_chunk(model, images, chunks[0], cfg, device)
    xyz = unproject_uv(cache, query_uv[:, 0], query_uv[:, 1], 0, device)
    uv = query_uv.astype(np.float32).copy()
    c_acc, R_acc, t_acc = 1.0, np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32)
    patch_emb, n_req = None, []

    for k, frames in enumerate(chunks):
        n_local = len(frames)
        s = cache["scale"]
        queries, uvs = _build_queries(xyz / s, uv, n_local)
        if k == 0:
            pred, pconf, patch_emb = _decode(model, cache, queries, uvs, device, cfg, return_patch_emb=True)
            patch_emb = patch_emb[:, :N, :]
        else:
            tiled = patch_emb.repeat(1, n_local, 1).to(device)
            pred, pconf = _decode(model, cache, queries, uvs, device, cfg, cached_patch_emb=tiled)
        pred = pred.reshape(n_local, N, 3) * s
        pconf = pconf.reshape(n_local, N)

        c_inv, R_inv, t_inv = invert_sim3(c_acc, R_acc, t_acc)
        for ell in range(n_local):
            g = frames[ell]
            pts_global = apply_sim3(pred[ell], c_inv, R_inv, t_inv)
            if np.isnan(traj[g, 0, 0]):
                traj[g], conf[g] = pts_global, pconf[ell]
            else:  # "smooth" overlap strategy (the frozen configuration)
                w = ell / max(cfg.overlap - 1, 1)
                traj[g] = (1 - w) * traj[g] + w * pts_global
                conf[g] = (1 - w) * conf[g] + w * pconf[ell]
        if k == n_chunks - 1:
            break

        ell_k = (k + 1) * stride - frames[0]
        cache_next = _encode_chunk(model, images, chunks[k + 1], cfg, device)
        n_overlap = min(n_local - ell_k, len(chunks[k + 1]))
        pts_k, pts_next = _alignment_points(cache, cache_next, ell_k, n_overlap, grid, device)
        c_loc, R_loc, t_loc = _chunk_sim3(pts_k, pts_next, cfg.confidence_percentile)
        xyz = apply_sim3(pred[ell_k], c_loc, R_loc, t_loc)
        K_next = cache_next["predictions"]["intrinsics"][0, 0].cpu().numpy()
        uv = project_to_uv(xyz, K_next)
        uv[:, 0] = np.clip(uv[:, 0], 0, W - 1)
        uv[:, 1] = np.clip(uv[:, 1], 0, H - 1)
        c_acc, R_acc, t_acc = compose_sim3(c_acc, R_acc, t_acc, c_loc, R_loc, t_loc)

        # oracle: chunk k's (b) Sim(3), global prediction -> ground truth, fitted on chunk k's frames
        h = (k + 1) * stride
        p, gref = traj[frames].reshape(-1, 3).astype(np.float64), gt_ref0[frames].reshape(-1, 3)
        v = np.isfinite(p).all(1) & np.isfinite(gref).all(1)
        ok = (np.isfinite(gt_ref0[h]).all(1) & np.isfinite(gt_uv[h]).all(1) & (gt_cam[h, :, 2] > 1e-6)
              & (gt_uv[h, :, 0] >= 0) & (gt_uv[h, :, 0] <= W - 1) & (gt_uv[h, :, 1] >= 0) & (gt_uv[h, :, 1] <= H - 1))
        if v.sum() >= 3 and ok.any():
            so, Ro, to = umeyama(p[v], gref[v])
            x_glob = ((gt_ref0[h, ok] - to) @ Ro) / so            # inverse of gt = so Ro p + to
            x_next = apply_sim3(x_glob.astype(np.float32), c_acc, R_acc, t_acc)
            xyz[ok] = x_next
            uv[ok] = gt_uv[h, ok]
        n_req.append(int(ok.sum()) if v.sum() >= 3 else 0)
        cache = cache_next

    return traj, conf, n_req


def _check(path, num_frames, query_chunk_size=None):
    """With no usable ground truth (all NaN) the loop must reproduce track_long_video; a second run of
    track_long_video gives the run-to-run noise floor (GPU kernels need not be deterministic)."""
    import json
    import torch
    from ff3d.data import tapvid_npz
    from point4d.inference import LongTrackConfig, track_long_video
    from point4d.loader import load_model
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    torch.manual_seed(0)
    model = load_model(config_path=str(root / "third_party/point4d/configs/point4d_vitg_3door.yaml"),
                       checkpoint_path=str(Path(__import__("os").environ.get("FF3D_CKPT", "checkpoints"))
                                           / "point4d" / "point4d_final.pt"), device="cuda")
    cfg = LongTrackConfig()
    if query_chunk_size:
        cfg.query_chunk_size = query_chunk_size
    seq = tapvid_npz.load(path, num_frames)
    idx, uv = tapvid_npz.first_frame_queries(seq)
    h0, w0 = seq.video.shape[1:3]
    uvm = (uv * [cfg.image_hw[1] / w0, cfg.image_hw[0] / h0]).astype(np.float32)
    a, ca = track_long_video(model, seq.video, uvm, cfg)
    a2, _ = track_long_video(model, seq.video, uvm, cfg)
    nan = np.full((len(seq.video), len(idx), 3), np.nan)
    b, cb, n = track_long_video_requery(model, seq.video, uvm, cfg, nan, nan, nan[..., :2], torch.device("cuda"))
    res = {"seq": seq.name, "T": len(seq.video), "identical": bool(np.array_equal(a, b, equal_nan=True)
                                                                 and np.array_equal(ca, cb, equal_nan=True)),
           "max_abs_diff": float(np.nanmax(np.abs(a - b))), "noise_floor": float(np.nanmax(np.abs(a - a2))),
           "n_requeried": n}
    print(json.dumps(res), flush=True)
    assert res["identical"] or res["max_abs_diff"] <= res["noise_floor"], res


if __name__ == "__main__":
    import sys
    _check(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else None)
