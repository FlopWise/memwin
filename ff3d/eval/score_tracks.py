"""Score saved 3D-track predictions against TAPVid-3D-format ground truth (WorldTrack protocol).

Per sequence: queries = tracks visible at frame 0; GT = those tracks in frame-0 camera coords over all
frames where GT is finite (occluded frames included); one global median-norm scale; EPE / APD over
{0.1, 0.3, 0.5, 1.0} m / survival. Also the same on dynamic points (GT path length > 1 cm, as in
OpenD4RT's evaluator). Subset numbers are means over sequences.

Usage: python -m ff3d.eval.score_tracks --gt 'data/.../po_mini/*.npz' --pred runs/<run>/pred/po_mini \
           --num-frames 64 --out runs/<run>/metrics_po_mini.json
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from ff3d.data import tapvid_npz
from ff3d.metrics.track3d import THRESHOLDS_M, apd, median_scale, track_metrics


def stratified(gt_ref0, pred, vis, inside, scale_mode="norm_ratio") -> dict:
    """Visibility-stratified EPE/APD with the same single global scale as the all-points protocol."""
    valid = np.isfinite(gt_ref0).all(-1) & np.isfinite(pred).all(-1)
    s = median_scale(np.nan_to_num(pred), np.nan_to_num(gt_ref0), valid, scale_mode)
    err = np.where(valid, np.linalg.norm(s * np.nan_to_num(pred) - np.nan_to_num(gt_ref0), axis=-1), np.nan)
    out = {}
    for name, m in (("visible", vis), ("occluded", ~vis & inside), ("out_of_frame", ~inside)):
        e = np.where(m, err, np.nan)
        n = int(np.isfinite(e).sum())
        out[name] = {"EPE": float(np.nanmean(e)) if n else float("nan"), "APD": apd(e, THRESHOLDS_M), "n": n}
    return out


def score_sequence(gt_ref0: np.ndarray, pred: np.ndarray, scale_mode: str) -> dict:
    gt_ok = np.isfinite(gt_ref0).all(-1)
    pred_ok = np.isfinite(pred).all(-1)
    valid = gt_ok & pred_ok
    gt = np.nan_to_num(gt_ref0)
    out = {"all": track_metrics(np.nan_to_num(pred), gt, valid, scale_mode)}
    # Non-finite predictions are excluded above (as in OpenD4RT's evaluator); count them so it is visible.
    out["n_nonfinite_pred"] = int((gt_ok & ~pred_ok).sum())
    path_len = np.nansum(np.linalg.norm(np.diff(gt_ref0, axis=0), axis=-1), axis=0)
    dyn = path_len > 0.01
    out["dyn_fraction"] = float(dyn.mean())
    if dyn.any():
        out["dyn"] = track_metrics(np.nan_to_num(pred[:, dyn]), gt[:, dyn], valid[:, dyn], scale_mode)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-frames", type=int, default=None)
    ap.add_argument("--scale-mode", default="norm_ratio", choices=["norm_ratio", "point_ratio"])
    args = ap.parse_args()

    per_seq = {}
    for p in sorted(glob.glob(args.gt)):
        name = Path(p).stem
        pf = Path(args.pred) / f"{name}.npz"
        if not pf.exists():
            continue
        pr = np.load(pf)
        seq = tapvid_npz.load(p, args.num_frames)
        gt = seq.tracks_ref0[:, pr["query_idx"]]
        r = score_sequence(gt, pr["traj"].astype(np.float64), args.scale_mode)
        from ff3d.eval.analyze_tracks import in_frame  # local import: analyze_tracks imports this module's deps
        inside = in_frame(seq.tracks_cam[:, pr["query_idx"]], seq.K_t, seq.video.shape[1:3])
        r["strat"] = stratified(gt, pr["traj"].astype(np.float64), seq.visibility[:, pr["query_idx"]], inside,
                                args.scale_mode)
        r["seconds"] = float(pr["seconds"])
        r["peak_mem_gb"] = float(pr["peak_mem_gb"])
        per_seq[name] = r

    def mean(key, part="all"):
        v = [s[part][key] for s in per_seq.values() if part in s and np.isfinite(s[part][key])]
        return float(np.mean(v)) if v else float("nan")

    summary = {
        "num_sequences": len(per_seq),
        "num_gt_files": len(glob.glob(args.gt)),
        "scale_mode": args.scale_mode,
        **{f"{k}": mean(k) for k in ("EPE", "APD", "Survival")},
        **{f"{k}_dyn": mean(k, "dyn") for k in ("EPE", "APD", "Survival")},
        "mean_seconds": float(np.mean([s["seconds"] for s in per_seq.values()])) if per_seq else float("nan"),
        "max_peak_mem_gb": float(max([s["peak_mem_gb"] for s in per_seq.values()], default=float("nan"))),
        "n_nonfinite_pred": int(sum(s["n_nonfinite_pred"] for s in per_seq.values())),
        # visibility-stratified (means over sequences that contain the state)
        **{f"{k}_{st}": float(np.nanmean([s["strat"][st][k] for s in per_seq.values() if s["strat"][st]["n"]]))
           for st in ("visible", "occluded", "out_of_frame") for k in ("EPE", "APD")},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"summary": summary, "per_sequence": per_seq}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
