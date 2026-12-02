"""Per-track keyframe re-anchoring for long-horizon 4D querying with a frozen short-clip query model (E01).

A video is processed in blocks B_j of L frames. Each track has an anchor keyframe a and a pixel p in a; for every
distinct anchor among the tracks, one window [a] + B_j is run through the query model with the anchor as view 0,
which yields the tracks' 3D positions at every frame of B_j in camera-a coordinates. Windows are registered to the
global frame (= frame-0 camera) through the anchor's known global pose plus one scale, estimated from the tracks'
known depths at the anchor — no overlap-based Sim(3).

Keyframes are the last frame of each block. Policies:
  fixed  — every track stays anchored at frame 0 (OpenD4RT-style anchor clip)
  naive  — every in-image track is re-anchored at every keyframe at its predicted pixel (no visibility test)
  verify — a track moves its anchor to keyframe k only if its predicted depth at k agrees with the surface depth the
           model predicts at that pixel when k is view 0 (|ratio − 1| < tau) and the pixel is inside the image;
           otherwise it keeps its previous anchor. If that would exceed `max_groups` distinct anchors, tracks with the
           oldest anchors are re-anchored naively at k (counted as `forced`).

`mem` > 0 adds up to `mem` memory keyframes (block-end frames between the anchor and the current block, evenly spaced,
always including the most recent) as extra context views of each window; only outputs for the current block are used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


FEAT_NAMES = ["c2d_0", "c2d_1", "c2d_2", "c2d_3", "c3d", "cdelta", "log_dmag", "log_head_disagree",
              "reproj_disagree", "inside_proj", "border_proj", "border_w2d", "log_depth", "dt"]  # dt appended by track()
DEPTH_TEST_FEATS = ["log_zratio", "surf_conf"]  # E05 z-buffer cue, inserted before dt


def feat_names(depth_test: bool = False) -> list[str]:
    return FEAT_NAMES[:-1] + (DEPTH_TEST_FEATS if depth_test else []) + FEAT_NAMES[-1:]


@dataclass
class WindowOut:
    X: np.ndarray       # (V, Q, 3) query points at each view's time, in view-0 camera coords (clip scale)
    uv: np.ndarray      # (V, Q, 2) predicted pixel of each query in each view (model resolution)
    c2w: np.ndarray     # (V, 4, 4) camera-to-clip-world (view 0 = identity)
    feat: np.ndarray | None = None  # (V, Q, len(feat_names()) - 1) per-query output features, without dt


class UniQuery4RAdapter:
    """Frames are preprocessed once; `run(frame_ids, query_px)` evaluates one window with frame_ids[0] as view 0.

    depth_test=True adds the E05 z-buffer features: the encoder outputs of each window are kept (the model's
    query-independent `encode` is wrapped to cache them) and the query decoder is run once more on the self-pairs
    (v, v) with a different probe pixel per view — the track's projected pixel — to read the surface point there."""

    def __init__(self, model, imgs: torch.Tensor, depth_test: bool = False):
        self.model, self.imgs = model, imgs  # imgs: (T, 3, H, W) on CPU, model resolution
        self.h, self.w = imgs.shape[-2:]
        self.depth_test = depth_test
        agg = model.query_pair_feats_aggregator
        if depth_test and not hasattr(agg, "_ff3d_encode"):
            agg._ff3d_encode = agg.encode

            def encode(*a, **k):
                agg._ff3d_cache = agg._ff3d_encode(*a, **k)
                return agg._ff3d_cache

            agg.encode = encode  # instance attribute shadows the method; forward() is otherwise untouched

    @torch.inference_mode()
    def run(self, frame_ids: list[int], query_px: np.ndarray, want_feat: bool = False) -> WindowOut:
        clip = self.imgs[frame_ids].cuda(non_blocking=True)
        uvn = torch.from_numpy(query_px / [self.w - 1, self.h - 1]).float().clamp(0, 1).cuda()
        out = self.model(clip, query_uv=uvn)
        V, Q = len(frame_ids), len(query_px)
        X = np.empty((V, Q, 3))
        uv = np.empty((V, Q, 2))
        X[0] = out["global_points"][0, 0].double().cpu().numpy()
        uv[0] = query_px
        w2d = out["warp2d"][0].double().cpu().numpy()  # [-1, 1] grid coordinates (verified by tools/probe_uniquery4r.py)
        w3d = out["warp3d"][0].double().cpu().numpy()
        for k, (s, t) in enumerate(out["pair_idx"]):
            if s == 0 and t > 0:
                X[t] = w3d[k]
                uv[t] = (w2d[k] + 1) / 2 * [self.w - 1, self.h - 1]
        E = np.tile(np.eye(4), (V, 1, 1))
        E[:, :3, :] = out["extrinsic"][0].double().cpu().numpy()  # world-to-camera, view 0 = identity
        feat = self._features(out, X, uv, E, V, Q) if want_feat else None
        if getattr(self.model.query_pair_feats_aggregator, "_ff3d_cache", None) is not None:
            self.model.query_pair_feats_aggregator._ff3d_cache = None  # free the cached encoder outputs
        return WindowOut(X, uv, np.linalg.inv(E), feat)

    @torch.inference_mode()
    def surface(self, out, probe_px: np.ndarray):
        """Self-pair (v, v) surface point (view-0 coords) and its warp3d confidence at probe_px[v] for each view v,
        decoded from the cached encoder outputs of the window that produced `out`. probe_px: (V, Q, 2) pixels."""
        m = self.model
        agg = m.query_pair_feats_aggregator
        pyr, mem = agg._ff3d_cache
        pidx = {p: k for k, p in enumerate(out["pair_idx"])}
        ids = torch.tensor([pidx[(v, v)] for v in range(len(probe_px))], device=mem.device)
        uv = torch.from_numpy(probe_px / [self.w - 1, self.h - 1]).float().clamp(0, 1).cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            # == aggregator.decode with a per-pair (instead of shared) query grid, then the two decoders (pair_forward)
            src_hidden = agg._sample_and_fuse([p[ids] for p in pyr], (uv * 2 - 1).unsqueeze(2))
            q = agg.query_proj(src_hidden)
            for blk in agg.cross_blocks:
                q = blk(q, mem[ids])
            res = m.query_pair_decoder(x=agg.readout(q))
            res.update(m.query_pair_decoder2(x=src_hidden))
        V, Q = probe_px.shape[:2]
        g = lambda key: res[key].float().reshape(V, Q, -1).double().cpu().numpy()  # decoders give (P, Q, C) or (P·Q, C)
        return g("warp3d"), g("warp3d_confidence")[..., 0]

    def _features(self, out, X, uv, E, V, Q):
        """Per (view, query) features from the model's own outputs (pair (0, v); self-pair (0, 0) for view 0)."""
        pidx = {p: k for k, p in enumerate(out["pair_idx"])}
        g = lambda key: out[key][0].double().cpu().numpy()  # (P, Q, C)
        c2d, c3d, cdel = g("warp2d_confidence"), g("warp3d_confidence"), g("warp3d_delta_confidence")
        ddir, dmag = g("warp3d_delta_direction"), g("warp3d_delta_magnitude")
        K = out["intrinsic"][0].double().cpu().numpy()
        src = X[0]
        dref = max(float(np.median(src[:, 2][src[:, 2] > 0])) if (src[:, 2] > 0).any() else 1.0, 1e-6)
        diag = float(np.hypot(self.w, self.h))
        F = np.zeros((V, Q, len(feat_names(self.depth_test)) - 1))
        P = np.zeros((V, Q, 2))  # projected pixels (depth-test probes)
        inside = np.zeros((V, Q), bool)
        for v in range(V):
            k = pidx[(0, v)]
            moved = src + ddir[k] * dmag[k]
            Xc = X[v] @ E[v, :3, :3].T + E[v, :3, 3]
            z = np.maximum(Xc[:, 2], 1e-6)
            proj = (Xc @ K[v].T)[:, :2] / z[:, None]
            bw = np.minimum.reduce([uv[v, :, 0], self.w - 1 - uv[v, :, 0], uv[v, :, 1], self.h - 1 - uv[v, :, 1]])
            # warp2d practically never leaves the image, so in-image cues come from projecting warp3d
            bp = np.minimum.reduce([proj[:, 0], self.w - 1 - proj[:, 0], proj[:, 1], self.h - 1 - proj[:, 1]])
            bp = np.where(Xc[:, 2] > 0, bp, -diag)
            F[v, :, 0:4] = c2d[k]
            F[v, :, 4] = c3d[k][:, 0]
            F[v, :, 5] = cdel[k][:, 0]
            F[v, :, 6] = np.log(dmag[k][:, 0] / dref + 1e-4)
            F[v, :, 7] = np.log(np.linalg.norm(X[v] - moved, axis=-1) / dref + 1e-4)
            F[v, :, 8] = np.linalg.norm(proj - uv[v], axis=-1) / diag
            F[v, :, 9] = (bp >= 0).astype(float)
            F[v, :, 10] = np.clip(bp / diag, -1, 1)
            F[v, :, 11] = np.clip(bw / diag, -1, 1)
            F[v, :, 12] = np.log(z / dref)
            P[v], inside[v] = proj, (bp >= 0) & (Xc[:, 2] > 1e-6)
        if self.depth_test:
            S, cs = self.surface(out, np.where(inside[..., None], P, 0.0))
            for v in range(V):
                zt = (X[v] @ E[v, :3, :3].T + E[v, :3, 3])[:, 2]
                zs = (S[v] @ E[v, :3, :3].T + E[v, :3, 3])[:, 2]
                ok = inside[v] & (zt > 1e-6) & (zs > 1e-6)
                F[v, :, 13] = np.where(ok, np.clip(np.log(np.maximum(zt, 1e-6) / np.maximum(zs, 1e-6)), -3, 3), 0.0)
                F[v, :, 14] = np.where(ok, cs[v], 0.0)
        return F


def _to_global(X, c2w_anchor, s):
    return X * s @ c2w_anchor[:3, :3].T + c2w_anchor[:3, 3]


def _cam_depth(Xg, c2w):
    """Depth of global points in the camera whose camera-to-global pose is c2w."""
    return ((Xg - c2w[:3, 3]) @ c2w[:3, :3])[..., 2]


def _memory(a: int, start: int, L: int, mem: int, mode: str = "spread", T: int | None = None) -> list[int]:
    """Up to `mem` block-end keyframes strictly between anchor a and the block starting at `start`.
    mode "spread" (the method): evenly spaced, always including the most recent; "recent" (ablation): the last `mem`;
    "global" (E07): `mem` frames evenly spaced over the whole video [0, T-1] (past and future), excluding the anchor and
    the frames of the current block."""
    if mode == "global":
        g = np.unique(np.round(np.linspace(0, T - 1, mem + 1)[1:]).astype(int)) if mem > 0 else []
        return [int(t) for t in g if t != a and not (start <= t < start + L)]
    cands = [t for t in range(L - 1, start, L) if t > a]
    if mem <= 0 or not cands:
        return []
    if len(cands) <= mem:
        return cands
    if mode == "recent":
        return cands[-mem:]
    pick = np.linspace(0, len(cands) - 1, mem).round().astype(int)
    return [cands[i] for i in sorted(set(pick.tolist()))]


def track(adapter, T: int, query_px: np.ndarray, L: int = 32, policy: str = "verify", tau: float = 0.1,
          max_groups: int = 4, mem: int = 0, want_feat: bool = False, offset: int = 0, mem_mode: str = "spread",
          want_cams: bool = False, register: bool = True):
    """register=False (T31 ablation): every window keeps its own predicted scale (s = 1) instead of being registered
    to the global frame through the anchor's known depths."""
    assert policy in ("fixed", "naive", "verify")
    N = len(query_px)
    traj = np.full((T, N, 3), np.nan)
    c2w_g = np.full((T, 4, 4), np.nan)
    anchor = np.zeros(N, int)
    anchor_px = query_px.astype(np.float64).copy()
    anchor_Xg = np.full((N, 3), np.nan)
    stats = {"blocks": 0, "passes": 0, "reanchored": 0, "kept_old_anchor": 0, "forced": 0, "max_groups_seen": 0}
    feats = None  # (T, N, n_feat) allocated at the first window (n_feat depends on the adapter)

    # offset > 0 shifts the block boundaries (first block is [0, offset)); used for the ensemble-spread baseline
    starts = ([0] if offset else []) + list(range(offset, T, L))
    blocks = [list(range(s, min(e, T))) for s, e in zip(starts, starts[1:] + [T])]
    for j, B in enumerate(blocks):
        groups = sorted(set(anchor.tolist()))
        stats["max_groups_seen"] = max(stats["max_groups_seen"], len(groups))
        main = max(groups, key=lambda a: (anchor == a).sum())
        k = B[-1]                      # this block's keyframe
        px_at_k = np.full((N, 2), np.nan)
        for a in groups:
            ids = np.nonzero(anchor == a)[0]
            frames = [a] + _memory(a, B[0], L, mem, mem_mode, T) + [t for t in B if t != a]
            if mem_mode == "global":  # keep views in temporal order after the anchor (fixed-horizon models embed time)
                frames = [a] + sorted(frames[1:])
            out = adapter.run(frames, anchor_px[ids], want_feat=want_feat)
            stats["passes"] += 1
            if a == 0 and j == 0:
                s, Ca = 1.0, np.eye(4)
            else:
                Ca = c2w_g[a]
                zg, zc = _cam_depth(anchor_Xg[ids], Ca), out.X[0, :, 2]
                ok = np.isfinite(zg) & (zc > 1e-6) & (zg > 1e-6)
                s = float(np.median(zg[ok] / zc[ok])) if (ok.any() and register) else 1.0
            for v, t in enumerate(frames):
                if t in B:
                    traj[t, ids] = _to_global(out.X[v], Ca, s)
                    if want_feat:
                        if feats is None:
                            feats = np.full((T, N, out.feat.shape[-1] + 1), np.nan, np.float32)
                        feats[t, ids, :-1] = out.feat[v]
                        feats[t, ids, -1] = np.log1p(abs(t - a))
            if a == main:  # the block's camera poses come from its largest group
                for v, t in enumerate(frames):
                    if t in B:
                        c = out.c2w[v].copy()
                        c[:3, 3] *= s
                        c2w_g[t] = Ca @ c
            px_at_k[ids] = out.uv[frames.index(k)]
        if j == 0:
            anchor_Xg[:] = traj[0]
        stats["blocks"] += 1
        if policy == "fixed" or j == len(blocks) - 1:
            continue

        # ---- re-anchoring at keyframe k ----
        inside = ((px_at_k[:, 0] >= 0) & (px_at_k[:, 0] <= adapter.w - 1)
                  & (px_at_k[:, 1] >= 0) & (px_at_k[:, 1] <= adapter.h - 1))
        if policy == "naive":
            take = inside
        else:
            cand = np.nonzero(inside)[0]
            take = np.zeros(N, bool)
            if len(cand) >= 3:
                probe = adapter.run([k], px_at_k[cand])  # surface depth at the pixels, k as view 0
                stats["passes"] += 1
                d_surf = probe.X[0, :, 2]
                z_trk = _cam_depth(traj[k, cand], c2w_g[k])
                good = np.isfinite(z_trk) & (d_surf > 1e-6) & (z_trk > 1e-6)
                if good.sum() >= 3:
                    sc = np.median(z_trk[good] / d_surf[good])
                    take[cand] = good & (np.abs(z_trk / (sc * d_surf) - 1) < tau)
            # bound the number of distinct anchors: re-anchor the oldest ones naively at k
            olds = sorted(set(anchor[~take].tolist()))
            if len(olds) + 1 > max_groups:
                for a in olds[: len(olds) + 1 - max_groups]:
                    forced = (anchor == a) & ~take & inside
                    stats["forced"] += int(forced.sum())
                    take |= forced
        stats["reanchored"] += int(take.sum())
        stats["kept_old_anchor"] += int((~take).sum())
        anchor[take] = k
        anchor_px[take] = px_at_k[take]
        anchor_Xg[take] = traj[k, take]
    if want_cams:  # T14: camera-to-global of every frame (block's largest group), translation in global units
        stats["c2w"] = c2w_g
    return (traj, stats, feats) if want_feat else (traj, stats)
