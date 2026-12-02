"""T32: memory windows for Point4D (its pre-registration).

Adapter for the frozen memory-window loop `ff3d.methods.reanchor.track` (policy fixed): one Point4D encoding per window
`frames` (frames[0] = the query frame 0), queries = frame-0 pixels lifted through the depth this window predicts at its
view 0 and expressed in the window's scene scale (as Point4D's own first chunk), the appearance patch embedding taken
once from the first window (as Point4D takes it at a query's birth), predictions multiplied back by the window's scale.
Runs inside third_party/point4d/.venv (point4d on sys.path, as ff3d.baselines.point4d_runner).
"""

from __future__ import annotations

import numpy as np
import torch

from ff3d.methods.reanchor import WindowOut
from point4d.inference.geometry import unproject_uv
from point4d.inference.longtrack import _build_queries, _decode, _encode_chunk


class Point4DAdapter:
    def __init__(self, model, video_rgb: np.ndarray, cfg, device=None):
        self.model, self.video, self.cfg = model, np.asarray(video_rgb), cfg
        self.device = device or next(model.parameters()).device
        self.h, self.w = cfg.image_hw
        self.patch_emb = None  # (1, N, C), from the first window
        self.n_windows = 0

    @torch.no_grad()
    def run(self, frame_ids, query_px, want_feat=False):
        frames = [int(f) for f in frame_ids]
        V, N = len(frames), len(query_px)
        cache = _encode_chunk(self.model, self.video, frames, self.cfg, self.device)
        s = cache["scale"]
        uv0 = np.asarray(query_px, dtype=np.float32)
        xyz = unproject_uv(cache, uv0[:, 0].copy(), uv0[:, 1].copy(), 0, self.device)
        queries, uvs = _build_queries(xyz / s, uv0, V)
        if self.patch_emb is None:
            pred, _, emb = _decode(self.model, cache, queries, uvs, self.device, self.cfg, return_patch_emb=True)
            self.patch_emb = emb[:, :N, :]
        else:
            tiled = self.patch_emb.repeat(1, V, 1).to(self.device)
            pred, _ = _decode(self.model, cache, queries, uvs, self.device, self.cfg, cached_patch_emb=tiled)
        self.n_windows += 1
        X = pred.reshape(V, N, 3).astype(np.float64) * s   # view-0 (= frame-0) camera coords, window scale
        uv = np.repeat(uv0[None].astype(np.float64), V, 0)  # placeholder: the fixed policy never re-anchors
        c2w = np.tile(np.eye(4), (V, 1, 1))                 # placeholder: cameras not needed
        return WindowOut(X, uv, c2w)
