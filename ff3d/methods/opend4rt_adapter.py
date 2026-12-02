"""OpenD4RT adapter for the window wrapper in ff3d/methods/reanchor.py (fixed-anchor policies only).

A window's frames are encoded once (OpenD4RT's `encode_video`), then each query (pixel in view 0) is decoded at every
view with t_src = 0, t_tgt = v, t_cam = 0, i.e. 3D positions in the view-0 camera — the anchor = global frame for the
fixed policy, so no camera poses are needed (c2w is returned as identity placeholders; the fixed policy never
uses them). cams=True (T14): c2w of each view from `opend4rt_cameras` (grid decoded in its own and the anchor camera). Preprocessing mirrors OpenD4RT's own evaluator: resize to the model's square input, aspect-ratio token
from the native size, query uv normalised by (W-1, H-1) of the original frames.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party" / "opend4rt"))

from ff3d.methods.reanchor import WindowOut  # noqa: E402
from infer_track_3d import _build_query_for_targets, _resize_video  # noqa: E402
from src.eval.tasks import _encode_model_memory, _model_clip_frames, _run_model_for_queries  # noqa: E402


class OpenD4RTAdapter:
    def __init__(self, model, video_rgb: np.ndarray, image_hw, query_chunk_size: int = 4096, times=None,
                 cams: bool = False):
        self.model, self.cams = model, cams
        self.h, self.w = video_rgb.shape[1:3]  # pixels are in original resolution
        vm = _resize_video(video_rgb, image_hw=image_hw)
        self.video = torch.from_numpy(vm).float().permute(0, 3, 1, 2) / 255.0  # (T, 3, h, w) on CPU
        self.aspect = torch.tensor([[self.w / self.h]], dtype=torch.float32).cuda()
        self.clip_frames = _model_clip_frames(model)
        self.chunk = query_chunk_size
        # real time of each local frame; windows are fed to the model in temporal order (its temporal embedding), with
        # the source = camera index at the position of frame_ids[0]. Default: local order = time order.
        self.times = np.arange(len(video_rgb)) if times is None else np.asarray(times)

    @torch.no_grad()
    def run(self, frame_ids, query_px, want_feat=False):
        assert len(frame_ids) <= self.clip_frames, f"window {len(frame_ids)} > model clip {self.clip_frames}"
        order = np.argsort(self.times[np.asarray(frame_ids)], kind="stable")  # temporal order of the window
        src = int(np.nonzero(order == 0)[0][0])  # position of the anchor (frame_ids[0]) in that order
        frame_ids = [frame_ids[i] for i in order]
        clip = self.video[frame_ids].unsqueeze(0).cuda()
        mem = _encode_model_memory(model=self.model, video_b=clip, aspect_b=self.aspect)
        V, Q = len(frame_ids), len(query_px)
        uvn = np.clip(query_px / [self.w - 1, self.h - 1], 0, 1).astype(np.float32)
        tt = np.repeat(np.arange(V, dtype=np.int64)[None], Q, 0).reshape(-1)  # query-major
        q = _build_query_for_targets(query_uv_norm=np.repeat(uvn, V, 0), t_src=np.full_like(tt, src), t_tgt=tt,
                                     t_cam=np.full_like(tt, src), device=clip.device)
        pred = _run_model_for_queries(model=self.model, video_b=clip, aspect_b=self.aspect, query=q,
                                      chunk_size=self.chunk, memory_b=mem)
        X = pred["xyz_3d"].numpy().reshape(Q, V, 3).transpose(1, 0, 2).astype(np.float64)
        uv = pred["uv_2d"].numpy().reshape(Q, V, 2).transpose(1, 0, 2).astype(np.float64) * [self.w - 1, self.h - 1]
        back = np.argsort(order)  # undo the temporal sort: outputs in the caller's frame order
        c2w = (opend4rt_cameras(self.model, clip, self.aspect, mem, np.arange(V), src, self.chunk)[0] if self.cams
               else np.tile(np.eye(4), (V, 1, 1)))
        return WindowOut(X[back], uv[back], c2w[back])


def opend4rt_cameras(model, clip, aspect, mem, local_targets, local_anchor, chunk, n_grid: int = 32):
    """T14: camera of each local target frame t in the anchor's camera (OpenD4RT has no camera head). A n_grid² pixel
    grid of frame t is decoded at t_src = t_tgt = t in camera t and in the anchor camera; the Umeyama fit between the two
    point sets gives camera-to-anchor [R | t] (ff3d.utils.cams.rigid_from_points). Returns (c2w (n, 4, 4), sigma (n,))."""
    from ff3d.utils.cams import grid_uv, rigid_from_points
    g = grid_uv(n_grid)
    G, n = len(g), len(local_targets)
    tt = np.repeat(np.asarray(local_targets, np.int64), G)
    uvq = np.tile(g, (n, 1))
    out = []
    for cam in (tt, np.full_like(tt, local_anchor)):
        q = _build_query_for_targets(query_uv_norm=uvq, t_src=tt, t_tgt=tt, t_cam=cam, device=clip.device)
        pr = _run_model_for_queries(model=model, video_b=clip, aspect_b=aspect, query=q, chunk_size=chunk, memory_b=mem)
        out.append(pr["xyz_3d"].numpy().reshape(n, G, 3).astype(np.float64))
    res = [rigid_from_points(out[0][i], out[1][i]) for i in range(n)]
    return np.stack([r[0] for r in res]), np.array([r[1] for r in res])
