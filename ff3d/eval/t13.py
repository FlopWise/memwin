"""T13 (its pre-registration): post-hoc analyses for the mock review of 2026-10-22, on saved predictions.

T13a dynamic / strongly moving points, T13b hard tracks independent of the encoded frames (sliding midpoint error) and
under each pair's own K, T13e camera-pose interpolation oracle (ground truth only). Per-sequence values, set means,
paired bootstrap (uniform-K - dense strategy of the same model) and the F1 parity classification.
  python -m ff3d.eval.t13 --spec configs/t13_spec.json --out <dir> [--sets ...]
Spec: {"<set>": {"gt": "<dir>", "T": <int>, "runs": {"<label>": "<run dir with pred/<set>/>"}}}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from ff3d.data import tapvid_npz
from ff3d.eval.hard_tracks import apd_of, bi_of, bootstrap, oracle
from ff3d.metrics.track3d import THRESHOLDS_M, median_scale

PAIRS = [("UQ uniform", "UQ windows"), ("UQ uniform", "UQ whole"), ("OD uniform", "OD windows"),
         ("OD uniform", "OD anchor"), ("P4D uniform", "P4D chunk")]
OWN_K = {"UQ": 64, "OD": 32, "P4D": 48}
MIN_TRACKS = 20
DELTA = 16                      # sliding midpoint spacing (frames)
SLIDE = {"slide2cm": 0.02, "slide5cm": 0.05}
HARD_CM = 0.05                  # T09 threshold, used with K_ref = 32 and with each pair's own K
STRONG_M = 0.10                 # strongly moving: max displacement from the frame-0 position
MARGIN = 0.012                  # F1 parity margin
POSE_KS = (16, 32, 48, 64, 128)
PX = (1, 2, 4, 8, 16)           # 2D thresholds at a 256-pixel image width


def sliding_difficulty(gt: np.ndarray, d: int = DELTA) -> np.ndarray:
    """Mean over t of |GT(t) - (GT(t-d) + GT(t+d)) / 2| per track (NaN if no valid triple)."""
    if len(gt) <= 2 * d:
        return np.full(gt.shape[1], np.nan)
    m = np.linalg.norm(gt[d:-d] - 0.5 * (gt[:-2 * d] + gt[2 * d:]), axis=-1)
    return np.nanmean(np.where(np.isfinite(m), m, np.nan), axis=0)


def subset_metrics(err: np.ndarray, mask: np.ndarray, prefix: str, out: dict) -> None:
    if mask.sum() < MIN_TRACKS:
        return
    e = err[:, mask]
    out[f"{prefix}"] = apd_of(e)
    out[f"{prefix}@0.05"] = apd_of(e, (0.05,))
    out[f"{prefix}_EPE"] = float(np.nanmean(e))


def sequence_masks(gt: np.ndarray) -> dict:
    valid = np.isfinite(gt).all(-1)
    path = np.nansum(np.linalg.norm(np.diff(gt, axis=0), axis=-1), axis=0)
    disp = np.nanmax(np.where(valid, np.linalg.norm(gt - gt[:1], axis=-1), np.nan), axis=0)
    masks = {"all": np.ones(gt.shape[1], bool), "dyn": path > 0.01, "strong": np.nan_to_num(disp) >= STRONG_M}
    a = sliding_difficulty(gt)
    for k, th in SLIDE.items():
        masks[k] = np.nan_to_num(a) >= th
    oerr = {}
    for K in sorted(set(OWN_K.values()) | {32}):
        o = np.linalg.norm(oracle(gt, K) - gt, axis=-1)
        oerr[K] = o
        dK = np.nanmean(np.where(valid, o, np.nan), axis=0)
        masks[f"hardK{K}"] = np.nan_to_num(dK) >= HARD_CM
    return masks, oerr


def run_set(name: str, cfg: dict) -> dict:
    runs = {lab: Path(d) / "pred" / name for lab, d in cfg["runs"].items()}
    per = {lab: {} for lab in runs}
    counts = {}
    for f in sorted(Path(cfg["gt"]).glob("*.npz")):
        avail = {lab: p / f"{f.stem}.npz" for lab, p in runs.items() if (p / f"{f.stem}.npz").exists()}
        if not avail:
            continue
        seq = tapvid_npz.load(str(f), cfg["T"], decode_all=False)
        q0 = None
        for lab, pf in avail.items():
            pr = np.load(pf)
            if q0 is None:
                q0 = pr["query_idx"]
                gt = seq.tracks_ref0[:, q0]
                masks, oerr = sequence_masks(gt)
                counts[f.stem] = {k: int(m.sum()) for k, m in masks.items()}
            assert np.array_equal(pr["query_idx"], q0), (name, f.stem, lab)
            pred = pr["traj"].astype(np.float64)
            valid = np.isfinite(gt).all(-1) & np.isfinite(pred).all(-1)
            sc = median_scale(np.nan_to_num(pred), np.nan_to_num(gt), valid)
            err = np.where(valid, np.linalg.norm(sc * np.nan_to_num(pred) - np.nan_to_num(gt), axis=-1), np.nan)
            r = {}
            for k, m in masks.items():
                subset_metrics(err, m, k, r)
            for K, o in oerr.items():
                r[f"BI_K{K}"], _ = bi_of(err, o)
                r[f"BI_K{K}@0.05"], _ = bi_of(err, o, (0.05,))
            per[lab][f.stem] = r
    keys = sorted({k for seqs in per.values() for v in seqs.values() for k in v})
    summ = {lab: {"n_seqs": len(seqs), **{k: _mean([v.get(k) for v in seqs.values()]) for k in keys},
                  **{f"n_{k}": int(sum(k in v for v in seqs.values())) for k in keys}}
            for lab, seqs in per.items() if seqs}
    boots, parity = {}, {}
    for a, b in cfg.get("pairs", PAIRS):
        if not per.get(a) or not per.get(b):
            continue
        common = sorted(set(per[a]) & set(per[b]))
        model = a.split()[0]
        for k in keys:
            if k.startswith("hardK") and not k.startswith(f"hardK{OWN_K[model]}") and not k.startswith("hardK32"):
                continue
            if k.startswith("BI_K") and not k.startswith((f"BI_K{OWN_K[model]}", "BI_K32")):
                continue
            diffs = [per[a][q].get(k, np.nan) - per[b][q].get(k, np.nan) for q in common]
            if "_EPE" in k:
                diffs = [-x for x in diffs]          # positive = uniform-K better, as for APD
            boots[f"{a} - {b} / {k}"] = bt = bootstrap(diffs)
            if k in ("all", "all@0.05", "dyn", "dyn@0.05", "strong", "strong@0.05") and bt["ci95"]:
                parity[f"{a} - {b} / {k}"] = classify(bt)
    return {"counts": counts, "summary": summ, "bootstrap": boots, "parity": parity, "per_sequence": per}


def classify(bt: dict) -> str:
    m, (lo, hi) = bt["mean_diff"], bt["ci95"]
    if m > 0 and lo > 0:
        return "uniform better"
    if m >= -MARGIN and hi >= -MARGIN:
        return "parity"
    return "dense better"


def _mean(vals):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else None


# ---------------------------------------------------------------- T13e camera-pose interpolation oracle
def interp_poses(P: np.ndarray, K: int) -> np.ndarray:
    """P: (T, 4, 4) frame-0 camera -> camera t. Keep K evenly spaced frames; slerp rotations, interpolate camera
    centres linearly."""
    T = len(P)
    keep = np.unique(np.linspace(0, T - 1, K).round().astype(int))
    R = Rotation.from_matrix(P[keep, :3, :3])
    C = -np.einsum("kji,kj->ki", P[keep, :3, :3], P[keep, :3, 3])           # centres in frame-0 coords
    t = np.arange(T)
    Ri = Slerp(keep, R)(t).as_matrix()
    Ci = np.stack([np.interp(t, keep, C[:, c]) for c in range(3)], -1)
    out = np.tile(np.eye(4), (T, 1, 1))
    out[:, :3, :3] = Ri
    out[:, :3, 3] = -np.einsum("tij,tj->ti", Ri, Ci)
    return out


def to_cam(P: np.ndarray, X: np.ndarray) -> np.ndarray:
    return np.einsum("tij,tnj->tni", P[:, :3, :3], X) + P[:, None, :3, 3]


def project(K_t: np.ndarray, Xc: np.ndarray) -> np.ndarray:
    uv = np.einsum("tij,tnj->tni", K_t, Xc)
    return uv[..., :2] / np.where(np.abs(uv[..., 2:3]) > 1e-9, uv[..., 2:3], np.nan)


def pose_set(name: str, cfg: dict) -> dict:
    rows = {f"K{K}": {"pose": [], "pose+track": []} for K in POSE_KS}
    speed = []
    for f in sorted(Path(cfg["gt"]).glob("*.npz")):
        seq = tapvid_npz.load(str(f), cfg["T"], decode_all=False)
        idx, _ = tapvid_npz.first_frame_queries(seq)
        if len(idx) == 0:
            continue
        P = seq.w2c
        rel = np.einsum("tij,tjk->tik", P[1:, :3, :3], np.transpose(P[:-1, :3, :3], (0, 2, 1)))
        ang = np.degrees(Rotation.from_matrix(rel).magnitude())
        speed.append(ang)
        X = seq.tracks_ref0[:, idx]
        true_c = to_cam(P, X)
        ok = np.isfinite(true_c).all(-1) & (true_c[..., 2] > 1e-6)
        W = seq.video.shape[2]
        uv_true = project(seq.K_t, true_c)
        for K in POSE_KS:
            Pi = interp_poses(P, K)
            for kind, Xs in (("pose", X), ("pose+track", oracle(X, K))):
                c = to_cam(Pi, Xs)
                e3 = np.where(ok, np.linalg.norm(c - true_c, axis=-1), np.nan)
                e2 = np.where(ok, np.linalg.norm(project(seq.K_t, c) - uv_true, axis=-1) * 256.0 / W, np.nan)
                e2 = np.where(np.isfinite(e2) & (c[..., 2] > 1e-6), e2, np.inf)   # behind the camera = miss
                e2 = np.where(ok, e2, np.nan)
                rows[f"K{K}"][kind].append({"apd3d_cam": apd_of(e3), "apd3d_cam@0.05": apd_of(e3, (0.05,)),
                                            "delta2d_avg": apd_of(e2, PX)})
    sp = np.concatenate(speed) if speed else np.zeros(0)
    res = {K: {kind: {m: _mean([r[m] for r in v]) for m in v[0]} if v else {} for kind, v in d.items()}
           for K, d in rows.items()}
    res["camera_speed_deg_per_frame"] = ({"median": float(np.median(sp)), "p95": float(np.percentile(sp, 95)),
                                          "frac_gt_1deg": float((sp > 1).mean()), "n_seqs": len(speed)}
                                         if sp.size else None)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", nargs="*", default=None)
    args = ap.parse_args()
    spec = json.loads(Path(args.spec).read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for s, cfg in spec.items():
        if args.sets and s not in args.sets:
            continue
        res = run_set(s, cfg)
        res["pose_oracle"] = pose_set(s, cfg)
        (out / f"t13_{s}.json").write_text(json.dumps(res, indent=1))
        print(f"== {s}: {len(res['counts'])} seqs; tracks", {k: sum(c[k] for c in res["counts"].values())
                                                              for k in next(iter(res["counts"].values()))}, flush=True)
        for k, v in res["parity"].items():
            b = res["bootstrap"][k]
            print(f"   {k:45s} {b['mean_diff']:+.4f} [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}] wins {b['wins']} -> {v}",
                  flush=True)
        po = res["pose_oracle"]
        print("   pose oracle", {K: (round(po[K]["pose"].get("apd3d_cam@0.05", np.nan), 3),
                                     round(po[K]["pose"].get("delta2d_avg", np.nan), 3)) for K in ("K32", "K64")},
              "speed", po["camera_speed_deg_per_frame"], flush=True)


if __name__ == "__main__":
    main()
