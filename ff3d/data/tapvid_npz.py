"""Loader for TAPVid-3D-format npz files (WorldTrack and TAPVid-3D share it).

Keys: images_jpeg_bytes (T,), tracks_XYZ (T, N, 3) in each frame's camera coords, visibility (T, N),
fx_fy_cx_cy (4,), optional extrinsics_w2c (T, 4, 4). Ground-truth tracks are re-expressed in the
frame-0 camera frame exactly as OpenD4RT's WorldTrack evaluator does (eval_track3d_in_worldtrack.py).
Depends only on numpy + cv2 so baseline venvs can import it via sys.path.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class TrackSequence:
    name: str
    video: np.ndarray        # (T, H, W, 3) uint8 RGB
    tracks_cam: np.ndarray   # (T, N, 3) per-frame camera coords
    tracks_ref0: np.ndarray  # (T, N, 3) frame-0 camera coords
    visibility: np.ndarray   # (T, N) bool
    K: np.ndarray            # (3, 3) intrinsics of frame 0
    w2c: np.ndarray          # (T, 4, 4), relative to frame 0 (identity at t=0)
    K_t: np.ndarray          # (T, 3, 3) per-frame intrinsics (repeats K unless the file stores per-frame values)


def _decode(b: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load(path: str | Path, num_frames: int | None = None, decode_all: bool = True) -> TrackSequence:
    """decode_all=False decodes only frame 0 (video has length 1; enough for the image size), for track-only analyses."""
    path = Path(path)
    pack = np.load(path, allow_pickle=True)
    T = len(pack["images_jpeg_bytes"])
    if num_frames is not None:
        T = min(T, num_frames)
    tracks = np.asarray(pack["tracks_XYZ"], np.float64)[:T]
    vis = np.asarray(pack["visibility"], bool)[:T]
    fx, fy, cx, cy = np.asarray(pack["fx_fy_cx_cy"], np.float64)
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    if "extrinsics_w2c" in pack.files:
        w2c = np.asarray(pack["extrinsics_w2c"], np.float64)[:T]
        w2c = w2c @ np.linalg.inv(w2c[0])  # make frame 0 the world frame
    else:  # static camera (e.g. PStudio in TAPVid-3D)
        w2c = np.tile(np.eye(4), (T, 1, 1))
    c2w = np.linalg.inv(w2c)
    ref0 = np.einsum("tij,tnj->tni", c2w[:, :3, :3], tracks) + c2w[:, None, :3, 3]
    K_t = np.asarray(pack["intrinsics_per_frame"], np.float64)[:T] if "intrinsics_per_frame" in pack.files else np.tile(K, (T, 1, 1))
    video = np.stack([_decode(b) for b in pack["images_jpeg_bytes"][: T if decode_all else 1]])
    return TrackSequence(path.stem, video, tracks, ref0, vis, K, w2c, K_t)


def first_frame_queries(seq: TrackSequence):
    """Indices and pixel coords (original resolution) of tracks visible and in front of the camera at t=0."""
    xyz = seq.tracks_cam[0]
    ok = seq.visibility[0] & (xyz[:, 2] > 1e-6) & np.isfinite(xyz).all(1)
    idx = np.nonzero(ok)[0]
    uv = (xyz[idx] @ seq.K.T)[:, :2] / xyz[idx, 2:3]
    return idx, uv
