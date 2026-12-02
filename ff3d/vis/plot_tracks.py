"""Failure-case figures for 3D-track predictions: first frame, top-down GT vs. prediction, EPE over time.

Picks the worst sequences by EPE from a score_tracks metrics JSON (or the ones named) and writes one PNG each.
Usage: python -m ff3d.vis.plot_tracks --gt '<glob>' --pred <dir> --metrics <metrics.json> --num-frames 150 \
           --out docs/repro/figs/<name> --worst 4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ff3d.data import tapvid_npz  # noqa: E402
from ff3d.metrics.track3d import median_scale  # noqa: E402


def figure(seq, pred, idx, out_png, n_show=12, seed=0):
    gt = seq.tracks_ref0[:, idx]
    vis = seq.visibility[:, idx]
    valid = np.isfinite(gt).all(-1) & np.isfinite(pred).all(-1)
    s = median_scale(np.nan_to_num(pred), np.nan_to_num(gt), valid)
    pr = s * pred
    err = np.where(valid, np.linalg.norm(pr - gt, axis=-1), np.nan)
    dyn = np.nansum(np.linalg.norm(np.diff(gt, axis=0), axis=-1), axis=0) > 0.01
    rng = np.random.default_rng(seed)
    pool = np.nonzero(dyn)[0] if dyn.sum() >= n_show else np.arange(gt.shape[1])
    show = rng.choice(pool, size=min(n_show, len(pool)), replace=False)

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    ax[0].imshow(seq.video[0])
    uv = (seq.tracks_cam[0, idx[show]] @ seq.K.T)
    ax[0].scatter(uv[:, 0] / uv[:, 2], uv[:, 1] / uv[:, 2], s=14, c=np.arange(len(show)), cmap="tab20")
    ax[0].set_title(f"{seq.name} frame 0 (shown queries)")
    ax[0].axis("off")
    for k, i in enumerate(show):
        c = plt.cm.tab20(k % 20)
        ax[1].plot(gt[:, i, 0], gt[:, i, 2], "-", color=c, lw=1.5)
        ax[1].plot(pr[:, i, 0], pr[:, i, 2], "--", color=c, lw=1.0)
        occ = ~vis[:, i]
        ax[1].scatter(pr[occ, i, 0], pr[occ, i, 2], s=3, color=c, marker="x")
    ax[1].set_title("top view x–z (solid GT, dashed pred, x = GT occluded)")
    ax[1].set_aspect("equal", adjustable="datalim")
    t = np.arange(len(gt))
    for name, m in (("static", ~dyn), ("dynamic", dyn)):
        if m.any():
            ax[2].plot(t, np.nanmean(err[:, m], axis=1), label=f"{name} (n={m.sum()})")
    ax[2].plot(t, np.nanmean(np.where(~vis, err, np.nan), axis=1), ":", label="GT-occluded points")
    ax[2].set_xlabel("frame")
    ax[2].set_ylabel("EPE (m, after global scale)")
    ax[2].legend()
    ax[2].set_title("error over time")
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-frames", type=int, default=None)
    ap.add_argument("--worst", type=int, default=4)
    ap.add_argument("--names", nargs="*", default=None)
    args = ap.parse_args()
    per = json.loads(Path(args.metrics).read_text())["per_sequence"]
    names = args.names or sorted(per, key=lambda n: -per[n]["all"]["EPE"])[: args.worst]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gt_dir = Path(args.gt).parent
    for n in names:
        seq = tapvid_npz.load(gt_dir / f"{n}.npz", args.num_frames)
        pr = np.load(Path(args.pred) / f"{n}.npz")
        figure(seq, pr["traj"].astype(np.float64), pr["query_idx"], out / f"{n}.png")
        print("wrote", out / f"{n}.png", "EPE", round(per[n]["all"]["EPE"], 3))


if __name__ == "__main__":
    main()
