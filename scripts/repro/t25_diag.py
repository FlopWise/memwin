"""T25 diagnostic after the feasibility gate (post hoc, ground truth only): is the motion real, and where is it?"""
import glob, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.data.make_hot3d_long import oracle  # noqa: E402

T = int(sys.argv[1]); out = sys.argv[2]
rows = []
for f in sorted(glob.glob(f"data/hot3d/T{T}/*.npz")):
    z = np.load(f, allow_pickle=True)
    X, W = z["tracks_XYZ"].astype(np.float64), z["extrinsics_w2c"]
    c2w = np.linalg.inv(W @ np.linalg.inv(W[0]))
    gt = np.einsum("tij,tnj->tni", c2w[:, :3, :3], X) + c2w[:, None, :3, 3]
    disp = np.linalg.norm(gt - gt[:1], axis=-1).max(0)
    speed = np.linalg.norm(np.diff(gt, axis=0), axis=-1)
    strong = disp >= 0.10
    r = {"clip": Path(f).stem, "strong_frac": float(strong.mean()), "disp_p50": float(np.median(disp)), "disp_p95": float(np.percentile(disp, 95)),
         "speed_p99_mps": float(np.percentile(speed, 99) * 30), "path_static_p50": float(np.median(speed[:, ~strong].sum(0))) if (~strong).any() else None}
    for K in (8, 16, 32, 64):
        e = np.linalg.norm(oracle(gt, K) - gt, axis=-1)
        r[f"K{K}"] = {"track_mean_max": float(e.mean(0).max()), "pf_ge5cm": float((e >= .05).mean()), "pf_ge2cm": float((e >= .02).mean()),
                      "strong_track_mean_p50": float(np.median(e[:, strong].mean(0))) if strong.any() else None,
                      "strong_track_max_p50": float(np.median(e[:, strong].max(0))) if strong.any() else None,
                      "strong_pf_ge5cm": float((e[:, strong] >= .05).mean()) if strong.any() else None}
    rows.append(r)
s = {"clips": len(rows), "strong_frac_mean": float(np.mean([r["strong_frac"] for r in rows])), "clips_strong_ge5pct": sum(r["strong_frac"] >= .05 for r in rows),
     "disp_p95_median": float(np.median([r["disp_p95"] for r in rows])), "static_path_p50": float(np.nanmedian([r["path_static_p50"] for r in rows if r["path_static_p50"] is not None]))}
for K in (8, 16, 32, 64):
    s[f"K{K}"] = {k: float(np.nanmean([r[f"K{K}"][k] if r[f"K{K}"][k] is not None else np.nan for r in rows])) for k in rows[0][f"K{K}"]}
print(json.dumps(s, indent=1))
json.dump({"summary": s, "clips": rows}, open(out, "w"), indent=1)
