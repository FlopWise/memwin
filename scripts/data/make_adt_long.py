"""T08: Aria Digital Twin clips in TAPVid-3D format (its pre-registration). Run with envs/adt/.venv/bin/python.

  render    raw ADT sequence -> cache npz (rotated RGB JPEGs, unrotated depth / segmentation, device, camera and
            object poses, instance table). --chunk k reproduces TAPVid-3D's clip k (timestamps [300k, 300k+300) that
            have image, depth and segmentation); --frames T takes the first T such frames.
  validate  compare a chunk cache with the released clip (WorldTrack adt_mini = TAPVid-3D minival): V1 frames,
            V2 trajectories, V3 cameras, V4 visibility (pre-registered gate)
  build     long clips from a cache: queries visible at frame 0 (seed 0), up to 1024 tracks per clip length

Frames follow tapnet/tapvid3d/annotation_generation/adt_utils.py (stream 214-1, linear camera f = 280 at 512 x 512,
rotated by -90 degrees); trajectories and visibility: ff3d/data/adt_tracks.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ff3d.data import adt_tracks as at  # noqa: E402

F, N = 280.0, 512
CHUNK = 300
DELTAS = [0.01, 0.02, 0.05, 0.1]


# ---------------------------------------------------------------- render (needs projectaria_tools) ---------------
def render(args):
    from projectaria_tools.core import calibration
    from projectaria_tools.core.stream_id import StreamId
    from projectaria_tools.projects import adt

    pp = adt.AriaDigitalTwinDataPathsProvider(str(args.seq_dir))
    gt = adt.AriaDigitalTwinDataProvider(pp.get_datapaths_by_device_num(0, False))
    sid = StreamId("214-1")
    ts = np.array(gt.get_aria_device_capture_timestamps_ns(sid))
    ts = ts[ts > gt.get_start_time_ns()]
    ts = ts[ts < gt.get_end_time_ns()]
    raw = gt.raw_data_provider_ptr()
    src = raw.get_device_calibration().get_camera_calib(raw.get_label_from_stream_id(sid))
    ident = calibration.get_linear_camera_calibration(1, 1, 1).get_transform_device_camera()
    dst = calibration.CameraCalibration("camera-rgb", calibration.CameraModelType.LINEAR,
                                        np.array([F, F, N / 2, N / 2]), ident, N, N, None, np.pi,
                                        "LinearCameraCalibration")
    if args.chunk is not None:
        cand, limit = ts[args.chunk * CHUNK:(args.chunk + 1) * CHUNK], CHUNK
    else:
        cand, limit = ts, args.frames

    jpegs, depth, seg, keep = [], [], [], []
    for t in cand:
        if len(keep) == limit:
            break
        d, s, im = (gt.get_depth_image_by_timestamp_ns(int(t), sid), gt.get_segmentation_image_by_timestamp_ns(int(t), sid),
                    gt.get_aria_image_by_timestamp_ns(int(t), sid))
        if not (im.is_valid() and d.is_valid() and s.is_valid()):
            continue
        rgb = calibration.distort_by_calibration(im.data().to_numpy_array(), dst, src)
        rgb = at.rot_image(rgb)
        jpegs.append(cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
        depth.append(calibration.distort_depth_by_calibration(d.data().to_numpy_array(), dst, src).astype(np.uint16))
        if args.seg == "all" or not seg:
            seg.append(calibration.distort_label_by_calibration(s.data().to_numpy_array(), dst, src).astype(np.uint64))
        keep.append(int(t))
    keep = np.array(keep, np.int64)
    print(json.dumps({"seq": Path(args.seq_dir).name, "candidates": int(len(cand)), "frames": int(len(keep)),
                      "total_timestamps": int(len(ts))}), flush=True)
    if args.frames and len(keep) < args.frames:
        print(json.dumps({"skipped": "fewer valid frames than requested"}), flush=True)
        return

    def m(se3):
        return np.asarray(se3.to_matrix(), np.float64).reshape(4, 4)

    dev = {"default": [], "interp": []}
    for t in keep:
        dev["default"].append(m(gt.get_aria_3d_pose_by_timestamp_ns(int(t)).data().transform_scene_device))
        dev["interp"].append(m(adt.get_interpolated_aria_3d_pose_at_timestamp_ns(gt, int(t)).data().transform_scene_device))
    ids = sorted(gt.get_instance_ids())
    info = {i: gt.get_instance_info_by_id(i) for i in ids}
    dyn = [i for i in ids if info[i].motion_type == adt.MotionType.DYNAMIC]
    obj = {"default": np.full((len(dyn), len(keep), 4, 4), np.nan), "interp": np.full((len(dyn), len(keep), 4, 4), np.nan)}
    row = {i: k for k, i in enumerate(dyn)}
    for j, t in enumerate(keep):
        for var, bb in (("default", gt.get_object_3d_boundingboxes_by_timestamp_ns(int(t))),
                        ("interp", adt.get_interpolated_object_3d_boundingboxes_at_timestamp_ns(gt, int(t)))):
            if not bb.is_valid():
                continue
            for i, b in bb.data().items():
                if i in row:
                    obj[var][row[i], j] = m(b.transform_scene_object)
    meta = {"seq": Path(args.seq_dir).name, "chunk": args.chunk, "frames_requested": args.frames,
            "n_timestamps_in_gt_range": int(len(ts)), "src_calib": str(src.get_model_name()) if hasattr(src, "get_model_name") else ""}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez(tmp, jpegs=np.array(jpegs, dtype=object), depth_mm=np.stack(depth), seg=np.stack(seg),
             seg_frames=np.arange(len(seg)), timestamps_ns=keep,
             T_scene_device_default=np.stack(dev["default"]), T_scene_device_interp=np.stack(dev["interp"]),
             T_device_cam_raw=m(src.get_transform_device_camera()), T_device_cam_adt=m(gt.get_aria_transform_device_camera(sid)),
             dyn_ids=np.array(dyn, np.int64), T_scene_obj_default=obj["default"], T_scene_obj_interp=obj["interp"],
             inst_ids=np.array(ids, np.int64),
             inst_type=np.array([str(info[i].instance_type) for i in ids]),
             inst_motion=np.array([str(info[i].motion_type) for i in ids]),
             inst_rigidity=np.array([str(info[i].rigidity_type) for i in ids]),
             inst_name=np.array([info[i].name for i in ids]), meta=json.dumps(meta))
    tmp.rename(out)


# ---------------------------------------------------------------- shared --------------------------------------------
def load_cache(path, pose="default", devcam="raw"):
    z = np.load(path, allow_pickle=True)
    Tc = z[f"T_scene_device_{pose}"] @ z[f"T_device_cam_{devcam}"]
    c = at.Cache(T_scene_cam=Tc, obj_ids=z["dyn_ids"], T_scene_obj=z[f"T_scene_obj_{pose}"], inst_ids=z["inst_ids"],
                 inst_ok=np.array([("OBJECT" in a) and ("RIGID" in b) for a, b in zip(z["inst_type"], z["inst_rigidity"])]),
                 inst_dynamic=np.array(["DYNAMIC" in a for a in z["inst_motion"]]), f=F, cx=N / 2, cy=N / 2, n=N)
    return c, z


def decode(b):
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def rot_err(Ra, Rb):
    c = (np.trace(Ra @ np.swapaxes(Rb, -1, -2), axis1=-2, axis2=-1) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def stats(e):
    e = e[np.isfinite(e)]
    return {"n": int(e.size), "median": float(np.median(e)) if e.size else None,
            "p95": float(np.percentile(e, 95)) if e.size else None, "max": float(e.max()) if e.size else None}


# ---------------------------------------------------------------- validate ------------------------------------------
def validate(args):
    rel = np.load(args.released, allow_pickle=True)
    res = {"cache": str(args.cache), "released": str(args.released)}
    c0, z = load_cache(args.cache)
    T = len(z["timestamps_ns"])
    # V1 frames
    ours = np.array([decode(b).reshape(-1, 3).mean(0) for b in z["jpegs"]])
    theirs = np.array([decode(b).reshape(-1, 3).mean(0) for b in rel["images_jpeg_bytes"]])
    res["V1"] = {"frames_ours": int(T), "frames_released": int(len(theirs))}
    if len(ours) == len(theirs):
        res["V1"]["max_abs_mean_diff"] = float(np.abs(ours - theirs).max())
    res["V1"]["pass"] = bool(len(ours) == len(theirs) and res["V1"]["max_abs_mean_diff"] <= 2.0)
    # V3 cameras: every variant, absolute (scene frame) and relative to frame 0
    R4 = np.eye(4)
    R4[:3, :3] = at.ROT
    W = np.asarray(rel["extrinsics_w2c"], np.float64)
    res["V3"] = {}
    for pose in ("default", "interp"):
        for devcam in ("raw", "adt"):
            for rot in (True, False):
                c, _ = load_cache(args.cache, pose, devcam)
                w2c = np.linalg.inv(c.T_scene_cam)
                if rot:
                    w2c = R4 @ w2c
                n = min(len(w2c), len(W))
                key = f"{pose}/{devcam}/{'rot' if rot else 'norot'}"
                rel_o, rel_t = w2c[:n] @ np.linalg.inv(w2c[0]), W[:n] @ np.linalg.inv(W[0])
                res["V3"][key] = {"abs_rot_deg": stats(rot_err(w2c[:n, :3, :3], W[:n, :3, :3])),
                                  "abs_trans_m": stats(np.linalg.norm(w2c[:n, :3, 3] - W[:n, :3, 3], axis=1)),
                                  "rel0_rot_deg": stats(rot_err(rel_o[:, :3, :3], rel_t[:, :3, :3])),
                                  "rel0_trans_m": stats(np.linalg.norm(rel_o[:, :3, 3] - rel_t[:, :3, 3], axis=1))}
    best = min(res["V3"], key=lambda k: res["V3"][k]["abs_rot_deg"]["median"] + 100 * res["V3"][k]["abs_trans_m"]["median"])
    b = res["V3"][best]
    res["V3_best"] = best
    res["V3_pass"] = bool(b["abs_rot_deg"]["median"] <= 0.1 and b["abs_trans_m"]["median"] <= 0.005)
    pose, devcam, _ = best.split("/")
    # V2 trajectories of the released queries (their 3D position at their query frame)
    q = np.asarray(rel["queries_xyt"], np.float64)
    tq = np.rint(q[:, 2]).astype(int)
    Q = np.asarray(rel["tracks_XYZ"], np.float64)
    n = min(T, len(Q))
    tq_ok = tq < n
    xy_unrot = at.pix_rot_to_unrot(q[:, :2], N)
    xi = np.clip(np.rint(xy_unrot[:, 0]).astype(int), 0, N - 1)
    yi = np.clip(np.rint(xy_unrot[:, 1]).astype(int), 0, N - 1)
    seg = z["seg"]
    inst = np.where(tq_ok, seg[np.minimum(tq, len(seg) - 1), yi, xi], 0) if len(seg) == T else np.zeros(len(q), int)
    Xq_rot = Q[np.minimum(tq, len(Q) - 1), np.arange(len(q))]
    Xq = Xq_rot @ at.ROT                                        # rotated -> unrotated camera (ROT is orthonormal)
    res["V2"] = {}
    for opose in ("default", "interp"):
        c, _ = load_cache(args.cache, pose, devcam)
        if opose != pose:
            c.T_scene_obj = np.load(args.cache, allow_pickle=True)[f"T_scene_obj_{opose}"]
        X, usable = at.trajectories_from_points(c, Xq, inst, np.minimum(tq, T - 1))
        Xr = at.to_rotated(X[:n])
        e = np.linalg.norm(Xr - Q[:n], axis=-1)[:, usable & tq_ok]
        dyn_rows = {int(i): bool(d) for i, d in zip(c.inst_ids, c.inst_dynamic)}
        dmask = np.array([dyn_rows.get(int(i), False) for i in inst])[usable & tq_ok]
        res["V2"][opose] = {"queries": int(len(q)), "usable": int((usable & tq_ok).sum()),
                            "err_m_all": stats(e.ravel()), "err_m_dynamic": stats(e[:, dmask].ravel()),
                            "err_m_static": stats(e[:, ~dmask].ravel()), "n_dynamic_tracks": int(dmask.sum())}
    v2 = res["V2"][pose]["err_m_all"]
    res["V2_pass"] = bool(v2["median"] is not None and v2["median"] <= 0.005 and v2["p95"] <= 0.02)
    # V2b back-projection of the released query pixels with our depth (pixel conventions and depth semantics)
    depth = z["depth_mm"].astype(np.float64) / 1000.0
    dq = np.where(tq_ok, depth[np.minimum(tq, T - 1), yi, xi], 0)
    res["V2b"] = {}
    for ray in (False, True):
        for shift in (0.0, 1.0):
            xy = xy_unrot.copy()
            xy[:, 1] += shift                                  # TAPVid-3D may use cx' = 256 instead of 255
            Xb = at.backproject(xy, dq, F, N / 2, N / 2, ray) @ at.ROT.T
            ok = (dq > 0) & tq_ok
            res["V2b"][f"{'ray' if ray else 'z'}_shift{shift:g}"] = stats(np.linalg.norm(Xb - Xq_rot, axis=1)[ok])
    fx, fy, cx, cy = np.asarray(rel["fx_fy_cx_cy"], np.float64)
    proj = np.c_[fx * Xq_rot[:, 0] / Xq_rot[:, 2] + cx, fy * Xq_rot[:, 1] / Xq_rot[:, 2] + cy]
    res["released_query_reprojection_px"] = stats(np.linalg.norm(proj - q[:, :2], axis=1))
    # V4 visibility agreement
    c, _ = load_cache(args.cache, pose, devcam)
    X, usable = at.trajectories_from_points(c, Xq, inst, np.minimum(tq, T - 1))
    relv = np.asarray(rel["visibility"], bool)[:n][:, usable & tq_ok]
    person = None
    if args.person:
        person = np.load(args.person)["person"]
    res["V4"] = {}
    for d in DELTAS:
        for use_p in ([False, True] if person is not None else [False]):
            v = at.visibility(c, X[:n], depth[:n], d, person[:n] if use_p else None)[:, usable & tq_ok]
            res["V4"][f"delta{d:g}{'_person' if use_p else ''}"] = {
                "agreement": float((v == relv).mean()), "ours_visible": float(v.mean()), "released_visible": float(relv.mean())}
    res["pass"] = bool(res["V1"]["pass"] and res["V2_pass"] and res["V3_pass"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("V1", "V3_best", "V3_pass", "V2_pass", "pass")}), flush=True)


# ---------------------------------------------------------------- build ---------------------------------------------
def build(args):
    c, z = load_cache(args.cache, args.pose, args.devcam)
    T_all = len(z["timestamps_ns"])
    depth = z["depth_mm"].astype(np.float32) / 1000.0
    seg0 = z["seg"][0]
    person = np.load(args.person)["person"] if args.person else None
    yy, xx = np.nonzero((depth[0] > 0) & (seg0 > 0) & (person[0] == 0 if person is not None else True))
    rng = np.random.default_rng(args.seed)
    pick = rng.choice(len(xx), size=min(args.candidates, len(xx)), replace=False)
    xy = np.c_[xx[pick], yy[pick]].astype(np.float64)
    inst = seg0[yy[pick], xx[pick]]
    X, usable = at.trajectories(c, xy, depth[0][yy[pick], xx[pick]].astype(np.float64), inst,
                                np.zeros(len(xy), int), ray_depth=args.ray_depth)
    name = Path(args.cache).stem
    for T in args.lengths:
        if T > T_all:
            print(json.dumps({"seq": name, "T": T, "skipped": f"only {T_all} frames"}), flush=True)
            continue
        Xt = X[:T]
        ok = usable & np.isfinite(Xt).all((0, 2))
        vis = at.visibility(c, Xt, depth[:T], args.delta, person[:T] if person is not None else None)
        ok &= vis[0] & at.flicker_ok(vis)
        cand = np.nonzero(ok)[0]
        sel = np.sort(np.random.default_rng(args.seed).choice(cand, size=min(args.max_queries, len(cand)), replace=False))
        tracks = at.to_rotated(Xt[:, sel])
        meta = {"seq": name, "T": T, "n_candidates_sampled": int(len(xy)), "n_valid": int(len(cand)),
                "n_queries": int(len(sel)), "seed": args.seed, "delta": args.delta, "pose": args.pose,
                "devcam": args.devcam, "ray_depth": bool(args.ray_depth), "person_mask": bool(args.person),
                "n_dynamic": int(np.isin(inst[sel], c.obj_ids).sum()), "jpeg_quality": 95,
                "timestamps_ns": [int(t) for t in z["timestamps_ns"][:T]]}
        out = Path(args.out_dir) / f"T{T}"
        out.mkdir(parents=True, exist_ok=True)
        tmp = out / f"{name}.tmp.npz"
        np.savez(tmp, images_jpeg_bytes=z["jpegs"][:T], tracks_XYZ=tracks.astype(np.float32), visibility=vis[:, sel],
                 fx_fy_cx_cy=at.rotated_intrinsics(F, N / 2, N / 2, N), extrinsics_w2c=at.w2c_rotated(c.T_scene_cam[:T]),
                 queries_xyt=np.c_[at.pix_unrot_to_rot(xy[sel], N), np.zeros(len(sel))], meta=json.dumps(meta))
        tmp.rename(out / f"{name}.npz")
        print(json.dumps({k: meta[k] for k in ("seq", "T", "n_valid", "n_queries", "n_dynamic")}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render")
    r.add_argument("--seq-dir", required=True)
    r.add_argument("--out", required=True)
    g = r.add_mutually_exclusive_group(required=True)
    g.add_argument("--chunk", type=int)
    g.add_argument("--frames", type=int)
    r.add_argument("--seg", choices=["all", "first"], default="first")
    v = sub.add_parser("validate")
    v.add_argument("--cache", required=True)
    v.add_argument("--released", required=True)
    v.add_argument("--person")
    v.add_argument("--out", required=True)
    b = sub.add_parser("build")
    b.add_argument("--cache", required=True)
    b.add_argument("--out-dir", required=True)
    b.add_argument("--lengths", type=int, nargs="+", default=[1000, 2000])
    b.add_argument("--delta", type=float, required=True)
    b.add_argument("--pose", default="default")
    b.add_argument("--devcam", default="raw")
    b.add_argument("--ray-depth", action="store_true")
    b.add_argument("--person")
    b.add_argument("--candidates", type=int, default=8192)
    b.add_argument("--max-queries", type=int, default=1024)
    b.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    {"render": render, "validate": validate, "build": build}[args.cmd](args)


if __name__ == "__main__":
    main()
