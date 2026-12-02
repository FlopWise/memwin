"""T25: HOT3D-Long clips in TAPVid-3D format from HOT3D-Clips (its pre-registration). Run with envs/adt/.venv/bin/python.

  runs      contiguous runs of train / Aria clips (gap < 50 ms) from clip_definitions.json -> data/hot3d/runs.json
  fetch     download the clip tars needed for the first --T frames of every run >= --T (Hugging Face, resumable)
  validate  gate: projected object models vs. the released amodal masks, in the original fisheye image; overlays
  build     clips: frames as ADT (linear f = 280, 512 x 512, rotated -90 deg), tracks on modelled objects
  gate      feasibility: hard tracks at K_ref = 32 (T09) and the ground-truth interpolation oracle

Geometry: ff3d/data/adt_tracks.py. A query is a pixel at frame 0 on the front surface of a modelled object (z-buffer of the
models in ground-truth pose, inside the object's modal mask, so not on a hand); it moves with T_world_from_object.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ff3d.data import adt_tracks as at  # noqa: E402

F, N = 280.0, 512
CLIP = 150
STREAM = "214-1"
RAW = ROOT / "data/raw/hot3d"
URL = "https://huggingface.co/datasets/bop-benchmark/hot3d/resolve/main"
THS = (0.1, 0.3, 0.5, 1.0)


def se3(p):
    w, x, y, z = p["quaternion_wxyz"]
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = p["translation_xyz"]
    return T


def rle_mask(m):
    a = np.zeros(m["height"] * m["width"], bool)
    r = m["rle"]
    for s, n in zip(r[0::2], r[1::2]):
        a[s:s + n] = True
    return a.reshape(m["height"], m["width"])


def cmd_runs(args):
    d = json.load(open(RAW / "clip_definitions.json"))
    ids = [str(c) for c in json.load(open(RAW / "clip_splits.json"))["train"]["Aria"]]
    by = {}
    for k in ids:
        v = d[k]
        ts = [f[STREAM] for f in v["per_frame_timestamps_ns"]]
        by.setdefault(v["sequence_id"], []).append((ts[0], ts[-1], len(ts), int(k)))
    runs = []
    for q in sorted(by):
        cur = None
        for a in sorted(by[q]):
            if cur is not None and (a[0] - cur["end"]) / 1e9 < 0.05:
                cur["clips"].append(a[3]); cur["frames"] += a[2]; cur["end"] = a[1]
            else:
                if cur: runs.append(cur)
                cur = {"sequence": q, "clips": [a[3]], "frames": a[2], "end": a[1]}
        runs.append(cur)
    for i, r in enumerate(runs):
        r["name"] = f"{r['sequence']}_c{r['clips'][0]:06d}"
    out = ROOT / "data/hot3d/runs.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(runs, open(out, "w"), indent=0)
    print({t: sum(r["frames"] >= t for r in runs) for t in (300, 500, 1000, 2000)}, "of", len(runs))


def load_runs(T):
    return [r for r in json.load(open(ROOT / "data/hot3d/runs.json")) if r["frames"] >= T]


def tar_path(c):
    return RAW / "train_aria" / f"clip-{c:06d}.tar"


def fetch_one(c):
    p = tar_path(c)
    if p.exists():
        return 0
    tmp = p.with_suffix(".part")
    subprocess.run(["curl", "-fsSL", "--retry", "8", "--retry-delay", "10", "-C", "-", "-o", str(tmp),
                    f"{URL}/train_aria/clip-{c:06d}.tar"], check=True)
    tmp.rename(p)
    return 1


def cmd_fetch(args):
    (RAW / "train_aria").mkdir(parents=True, exist_ok=True)
    (RAW / "models").mkdir(parents=True, exist_ok=True)
    for f in ["models_info.json"] + [f"obj_{i:06d}.glb" for i in range(1, 34)]:
        if not (RAW / "models" / f).exists():
            subprocess.run(["curl", "-fsSL", "--retry", "5", "-o", str(RAW / "models" / f), f"{URL}/object_models_eval/{f}"], check=True)
    need = sorted({c for r in load_runs(args.T) for c in r["clips"][:int(np.ceil(args.T / CLIP))]})
    with mp.Pool(args.jobs) as pool:
        got = sum(pool.imap_unordered(fetch_one, need))
    print(f"{len(need)} tars needed, {got} fetched", flush=True)


def frames_of(run, T):
    """Yields per frame: (jpeg bytes, cameras dict, objects dict), the first T frames in order."""
    n = 0
    for c in run["clips"]:
        with tarfile.open(tar_path(c)) as tf:
            by = {}
            for m in tf.getmembers():
                if not m.name.split(".")[0].isdigit():    # __hand_shapes.json__
                    continue
                by.setdefault(m.name.split(".")[0], {})[m.name.split(".", 1)[1]] = m
            for fid in sorted(by):
                if n == T:
                    return
                g = by[fid]
                yield (tf.extractfile(g[f"image_{STREAM}.jpg"]).read(), json.load(tf.extractfile(g["cameras.json"]))[STREAM],
                       json.load(tf.extractfile(g["objects.json"])))
                n += 1


def calibs(cam):
    from projectaria_tools.core import calibration
    ident = calibration.get_linear_camera_calibration(1, 1, 1).get_transform_device_camera()
    c = cam["calibration"]
    src = calibration.CameraCalibration("camera-rgb", calibration.CameraModelType.FISHEYE624, np.array(c["projection_params"]),
                                        ident, c["image_width"], c["image_height"], None, np.pi, "src")
    dst = calibration.CameraCalibration("camera-rgb", calibration.CameraModelType.LINEAR, np.array([F, F, N / 2, N / 2]), ident,
                                        N, N, None, np.pi, "LinearCameraCalibration")
    return src, dst


def load_mesh(bop_id, cache={}):
    import trimesh
    if bop_id not in cache:
        s = trimesh.load(RAW / "models" / f"obj_{int(bop_id):06d}.glb")
        m = s.to_geometry() if hasattr(s, "to_geometry") else s
        cache[bop_id] = (np.asarray(m.vertices, np.float64), np.asarray(m.faces), np.asarray(m.face_normals, np.float64))
    return cache[bop_id]


def zbuffer(objs, T_world_cam):
    """Unrotated linear camera at one frame: per pixel depth, object bop id, normal in the object's frame."""
    depth = np.full((N, N), np.inf)
    ids = np.zeros((N, N), np.int64)
    normal = np.zeros((N, N, 3))
    w2c = np.linalg.inv(T_world_cam)
    for k, v in objs.items():
        o = v[0] if isinstance(v, list) else v
        V, Fc, Nm = load_mesh(k)
        X = at.apply(w2c @ se3(o["T_world_from_object"]), V)
        uv, z = at.project(X, F, N / 2, N / 2)
        for fi, tri in enumerate(Fc):
            if (z[tri] <= 0.02).any():
                continue
            p = uv[tri]
            x0, x1 = int(np.floor(p[:, 0].min())), int(np.ceil(p[:, 0].max()))
            y0, y1 = int(np.floor(p[:, 1].min())), int(np.ceil(p[:, 1].max()))
            if x1 < 0 or y1 < 0 or x0 >= N or y0 >= N:
                continue
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, N - 1), min(y1, N - 1)
            xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
            d = (p[1, 1] - p[2, 1]) * (p[0, 0] - p[2, 0]) + (p[2, 0] - p[1, 0]) * (p[0, 1] - p[2, 1])
            if abs(d) < 1e-9:
                continue
            a = ((p[1, 1] - p[2, 1]) * (xs - p[2, 0]) + (p[2, 0] - p[1, 0]) * (ys - p[2, 1])) / d
            b = ((p[2, 1] - p[0, 1]) * (xs - p[2, 0]) + (p[0, 0] - p[2, 0]) * (ys - p[2, 1])) / d
            c = 1 - a - b
            ins = (a >= 0) & (b >= 0) & (c >= 0)
            if not ins.any():
                continue
            zz = 1 / (a / z[tri[0]] + b / z[tri[1]] + c / z[tri[2]])    # perspective-correct depth
            yi, xi = ys[ins], xs[ins]
            closer = zz[ins] < depth[yi, xi]
            yi, xi = yi[closer], xi[closer]
            depth[yi, xi] = zz[ins][closer]
            ids[yi, xi] = int(k)
            normal[yi, xi] = Nm[fi]
    depth[~np.isfinite(depth)] = 0
    return depth, ids, normal


def build_one(job):
    from projectaria_tools.core import calibration
    run, T, seed, ncand, maxq, outdir = job
    out = Path(outdir) / f"{run['name']}.npz"
    if out.exists():
        return {"seq": run["name"], "T": T, "skipped": "exists"}
    jpegs, Tc, poses, labels = [], [], [], []
    src = dst = None
    for jb, cam, objs in frames_of(run, T):
        if src is None:
            src, dst = calibs(cam)
        im = cv2.imdecode(np.frombuffer(jb, np.uint8), cv2.IMREAD_COLOR)
        lin = calibration.distort_by_calibration(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), dst, src)
        jpegs.append(cv2.imencode(".jpg", cv2.cvtColor(at.rot_image(lin), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
        Tc.append(se3(cam["T_world_from_camera"]))
        lab = np.zeros((N, N), np.uint16)
        pose = {}
        for k, v in objs.items():
            o = v[0] if isinstance(v, list) else v
            pose[k] = se3(o["T_world_from_object"])
            mm = o.get("masks_modal", {}).get(STREAM)
            if mm and mm["rle"]:
                ml = calibration.distort_label_by_calibration(rle_mask(mm).astype(np.uint8), dst, src)
                lab[ml > 0] = int(k)
        labels.append(lab)
        poses.append(pose)
        if len(jpegs) == 1:
            objs0, lab0 = objs, lab
    Tc = np.stack(Tc)
    ids = sorted({k for p in poses for k in p}, key=int)
    To = np.full((len(ids), T, 4, 4), np.nan)
    for j, k in enumerate(ids):
        for t, p in enumerate(poses):
            if k in p:
                To[j, t] = p[k]
    iid = np.array([int(k) for k in ids], np.int64)
    c = at.Cache(T_scene_cam=Tc, obj_ids=iid, T_scene_obj=To, inst_ids=iid, inst_ok=np.ones(len(iid), bool),
                 inst_dynamic=np.ones(len(iid), bool), f=F, cx=N / 2, cy=N / 2, n=N)
    depth, zid, normal = zbuffer(objs0, Tc[0])
    yy, xx = np.nonzero((zid > 0) & (zid == lab0))
    if len(xx) == 0:
        return {"seq": run["name"], "T": T, "skipped": "no candidates"}
    pick = np.random.default_rng(seed).choice(len(xx), size=min(ncand, len(xx)), replace=False)
    xy = np.c_[xx[pick], yy[pick]].astype(np.float64)
    inst, nrm = zid[yy[pick], xx[pick]], normal[yy[pick], xx[pick]]
    X, usable = at.trajectories(c, xy, depth[yy[pick], xx[pick]], inst, np.zeros(len(xy), int))
    row = {int(k): j for j, k in enumerate(iid)}
    o = np.array([row[int(i)] for i in inst])
    uv, z = at.project(X, F, N / 2, N / 2)
    ui, vi = np.rint(uv[..., 0]), np.rint(uv[..., 1])
    inside = np.isfinite(z) & (z > 1e-6) & (ui >= 0) & (ui <= N - 1) & (vi >= 0) & (vi <= N - 1)
    ui, vi = np.where(inside, ui, 0).astype(int), np.where(inside, vi, 0).astype(int)
    L = np.stack(labels)
    onmask = L[np.arange(T)[:, None], vi, ui] == inst[None]
    w2c = np.linalg.inv(Tc)
    Ro = To[o][:, :, :3, :3].transpose(1, 0, 2, 3)                   # (T, M, 3, 3)
    n_cam = np.einsum("tij,tmjk,mk->tmi", w2c[:, :3, :3], Ro, nrm)
    front = (n_cam * X).sum(-1) < 0
    vis = inside & onmask & front
    ok = usable & np.isfinite(X).all((0, 2)) & vis[0] & at.flicker_ok(vis)
    cand = np.nonzero(ok)[0]
    if len(cand) == 0:
        return {"seq": run["name"], "T": T, "skipped": "no valid track"}
    sel = np.sort(np.random.default_rng(seed).choice(cand, size=min(maxq, len(cand)), replace=False))
    meta = {"seq": run["sequence"], "run": run["name"], "T": T, "n_candidates_sampled": int(len(xy)), "n_valid": int(len(cand)),
            "n_queries": int(len(sel)), "seed": seed, "objects": [int(i) for i in iid], "jpeg_quality": 95}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez(tmp, images_jpeg_bytes=np.array(jpegs, dtype=object), tracks_XYZ=at.to_rotated(X[:, sel]).astype(np.float32),
             visibility=vis[:, sel], fx_fy_cx_cy=at.rotated_intrinsics(F, N / 2, N / 2, N), extrinsics_w2c=at.w2c_rotated(Tc),
             queries_xyt=np.c_[at.pix_unrot_to_rot(xy[sel], N), np.zeros(len(sel))], instance=inst[sel],
             meta=json.dumps(meta))
    tmp.rename(out)
    return {k: meta[k] for k in ("run", "T", "n_valid", "n_queries")} | {"visible": float(vis[:, sel].mean())}


def cmd_build(args):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    cv2.setNumThreads(1)
    out = ROOT / f"data/hot3d/T{args.T}"
    runs = load_runs(args.T)
    if args.limit:
        runs = runs[:args.limit]
    jobs = [(r, args.T, args.seed, args.candidates, args.max_queries, str(out)) for r in runs]
    with mp.Pool(args.jobs) as pool:
        for r in pool.imap_unordered(build_one, jobs):
            print(json.dumps(r), flush=True)


def cmd_validate(args):
    """Projected models vs. released amodal masks in the fisheye image (pass: mean IoU >= 0.9), and overlays."""
    from projectaria_tools.core import calibration  # noqa: F401
    runs = load_runs(args.T)
    idx = np.random.default_rng(0).choice(len(runs), size=min(args.n, len(runs)), replace=False)
    res = {}
    for i in idx:
        run = runs[int(i)]
        ious, areas = [], []
        for t, (jb, cam, objs) in enumerate(frames_of(run, args.T)):
            if t % 30:
                continue
            src, dst = calibs(cam)
            w2c = np.linalg.inv(se3(cam["T_world_from_camera"]))
            for k, v in objs.items():
                o = v[0] if isinstance(v, list) else v
                a = o.get("masks_amodal", {}).get(STREAM)
                if not a or not a["rle"]:
                    continue
                gt = rle_mask(a)
                if gt.sum() < 300:
                    continue
                V, Fc, _ = load_mesh(k)
                X = at.apply(w2c @ se3(o["T_world_from_object"]), V)
                P = np.full((len(V), 2), np.nan)
                for j in np.nonzero(X[:, 2] > 0.02)[0]:
                    q = src.project(X[j])
                    if q is not None:
                        P[j] = np.asarray(q).ravel()[:2]
                m = np.zeros(gt.shape, np.uint8)
                tris = P[Fc]
                good = np.isfinite(tris).all((1, 2))
                for tr in tris[good]:
                    cv2.fillConvexPoly(m, np.rint(tr).astype(np.int32), 1)
                ious.append(((m > 0) & gt).sum() / max(((m > 0) | gt).sum(), 1))
                areas.append(int(gt.sum()))
        res[run["name"]] = {"n": len(ious), "mean_iou": float(np.mean(ious)) if ious else None,
                            "p10_iou": float(np.percentile(ious, 10)) if ious else None}
        print(run["name"], res[run["name"]], flush=True)
    vals = [v["mean_iou"] for v in res.values() if v["mean_iou"] is not None]
    res["pass"] = bool(vals and min(vals) >= 0.9)
    print("PASS" if res["pass"] else "FAIL", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(args.out, "w"), indent=1)
    sys.exit(0 if res["pass"] else 1)


def oracle(gt, K=32):
    T = len(gt)
    keep = np.unique(np.linspace(0, T - 1, K).round().astype(int))
    j = np.clip(np.searchsorted(keep, np.arange(T), side="right") - 1, 0, len(keep) - 2)
    w = (np.arange(T) - keep[j]) / (keep[j + 1] - keep[j])
    return (1 - w)[:, None, None] * gt[keep[j]] + w[:, None, None] * gt[keep[j + 1]]


def cmd_gate(args):
    """Feasibility (T25, before any model): hard tracks at K_ref = 32 and the interpolation oracle, per set."""
    per = {}
    for f in sorted((ROOT / f"data/hot3d/T{args.T}").glob("*.npz")):
        z = np.load(f, allow_pickle=True)
        X, W = z["tracks_XYZ"].astype(np.float64), z["extrinsics_w2c"]
        c2w = np.linalg.inv(W @ np.linalg.inv(W[0]))
        gt = np.einsum("tij,tnj->tni", c2w[:, :3, :3], X) + c2w[:, None, :3, 3]
        e = np.linalg.norm(oracle(gt) - gt, axis=-1)
        d = e.mean(0)
        path = np.linalg.norm(np.diff(gt, axis=0), axis=-1).sum(0)
        dyn = path > 0.01
        per[f.stem] = {"tracks": int(gt.shape[1]), "hard5": int((d >= .05).sum()), "hard20": int((d >= .2).sum()), "dyn": int(dyn.sum()),
                       "apd": float(np.mean([(e < t).mean() for t in THS])),
                       "dyn_at_5cm": float((e[:, dyn] < .05).mean()) if dyn.any() else None}
    n = sum(v["tracks"] for v in per.values())
    h = sum(v["hard5"] for v in per.values())
    summ = {"clips": len(per), "tracks": n, "hard5_frac": h / max(n, 1), "hard20_frac": sum(v["hard20"] for v in per.values()) / max(n, 1),
            "dyn_frac": sum(v["dyn"] for v in per.values()) / max(n, 1), "seqs_ge20_hard": sum(v["hard5"] >= 20 for v in per.values()),
            "oracle_apd": float(np.mean([v["apd"] for v in per.values()])),
            "oracle_dyn_5cm": float(np.mean([v["dyn_at_5cm"] for v in per.values() if v["dyn_at_5cm"] is not None]))}
    print(json.dumps(summ, indent=1), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump({"summary": summ, "per_clip": per}, open(args.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("runs")
    p = sub.add_parser("fetch"); p.add_argument("--T", type=int, default=500); p.add_argument("--jobs", type=int, default=12)
    p = sub.add_parser("validate"); p.add_argument("--T", type=int, default=500); p.add_argument("--n", type=int, default=5); p.add_argument("--out")
    p = sub.add_parser("build"); p.add_argument("--T", type=int, required=True); p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--candidates", type=int, default=8192)
    p.add_argument("--max-queries", type=int, default=1024); p.add_argument("--limit", type=int, default=0)
    p = sub.add_parser("gate"); p.add_argument("--T", type=int, required=True); p.add_argument("--out")
    args = ap.parse_args()
    {"runs": cmd_runs, "fetch": cmd_fetch, "validate": cmd_validate, "build": cmd_build, "gate": cmd_gate}[args.cmd](args)


if __name__ == "__main__":
    main()
