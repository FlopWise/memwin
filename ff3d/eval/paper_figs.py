"""Paper figures and derived numbers, computed only from logged run artifacts (metrics_*.json, pred/*.npz).

  python -m ff3d.eval.paper_figs --out <dir>      # writes figures (PDF) + derived.json into <dir>

Figures (colour: reference categorical palette, validated with the dataviz validator; ordinal blue ramp for
visibility states; secondary encoding by line style / marker so identity is never colour-alone):
  efficiency.pdf  peak GPU memory and time per clip vs video length (PointOdyssey-test 500/1000/2000)
  error_share.pdf share of point-frames vs share of total end-point error per visibility state (UniQuery4R memory windows)
  gallery.pdf     supplementary: teaser-style tracks on four clips chosen by rule (see gallery())
  failure.pdf     per-frame error on the ADT clip where whole-clip encoding beats memory windows by the most
  pareto.pdf      APD vs time per clip, every strategy, DR-late-600
  interp.pdf      F3: APD of interpolated ground truth vs K per set, share of tracks 32 frames miss by >= 5 cm
  hard_example.pdf supplementary: one hard track of UniQuery4R memory windows / uniform-64 on PO-2000 (rule in code)
  scale_drift.pdf  supplementary (F2): per-frame scale after the global scale, OpenD4RT strategies and Point4D, PO-1000
  teaser.pdf      former page-1 figure (until 2026-11-06): tracks of three strategies drawn on a PointOdyssey-1000 clip,
                  encoded-frame timeline, APD vs time per clip of every query model on PO-1000
  qual_po2000.pdf main text: Point4D chunk-and-chain vs Point4D + MemWin tracks on one PO-2000 clip (rule in code)
  qual_hot3d.pdf  same on HOT3D-1000; tried first, not used (see qual_hot3d)
  teaser_memwin.pdf page-1 figure: official long-video mode vs MemWin per test set (OpenD4RT, Point4D), APD vs time
                  per clip on PO-1000 for every model and strategy (metrics only)
Selection rules are fixed in code (no hand-picking): dynamic points sampled with seed 0; teaser clip:
median (uniform-64 - whole clip) APD difference over the PO-1000 clips. Predictions of runs made on the first cluster
are read from their regenerations in test/T13r (reproduction check, APD within 0.0004 of the logged runs on PO-1000).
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

R = Path("runs/test")
PRED = Path("runs/test")  # where pred/*.npz live (the logged metrics may be elsewhere, see --root)
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
# name, colour, linestyle, marker, run dirs per horizon
METHODS = [
    ("UniQuery4R + memory windows", "#2a78d6", "-", "o", {500: "T01_uq_memwin", 1000: "T01_uq_memwin", 2000: "T02_uq_memwin"}),
    ("UniQuery4R whole clip", "#eb6834", "--", "s", {500: "T01_uq_whole", 1000: "T01_uq_whole", 2000: None}),
    ("OpenD4RT + memory windows", "#1baf7a", "-", "^", {500: "T01_od_memwin", 1000: "T01_od_memwin", 2000: "T02_od_memwin"}),
    ("OpenD4RT official", "#eda100", "--", "v", {500: "T01_od_official", 1000: "T01_od_official", 2000: "T02_od_official"}),
    ("Point4D official", "#e87ba4", ":", "D", {500: "T01_point4d", 1000: "T01_point4d", 2000: "T02_point4d"}),
]
STATES = [("visible", "#86b6ef"), ("occluded", "#2a78d6"), ("out_of_frame", "#104281")]
GPU_GIB = 139.80  # usable H200 capacity reported by PyTorch in the OOM message of test/T02_uq_whole
SETS = {"po_test500": ("PO-500", "data/po_long/test_T500", 500), "po_test1000": ("PO-1000", "data/po_long/test_T1000", 1000),
        "po_test2000": ("PO-2000", "data/po_long/test_T2000", 2000), "dr_test300": ("DR-300", "data/dr_long/test_T300", 300),
        "adt300": ("ADT-300", "data/worldtrack/worldtrack_release/adt_mini", 300),
        "pstudio150": ("PStudio-150", "data/tapvid3d/pstudio", 150)}


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=7)
    ax.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def metrics(run, s):
    return json.loads((R / run / f"metrics_{s}.json").read_text())


def efficiency(out: Path, derived: dict):
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.3))
    d = {}
    for name, c, ls, mk, runs in METHODS:
        xs, mem, sec = [], [], []
        for T, run in runs.items():
            if run is None:
                continue
            m = metrics(run, f"po_test{T}")["summary"]
            xs.append(T), mem.append(m["max_peak_mem_gb"]), sec.append(m["mean_seconds"])
        d[name] = {"frames": xs, "peak_gib": mem, "sec_per_clip": sec}
        for ax, ys in zip(axes, (mem, sec)):
            ax.plot(xs, ys, color=c, linestyle=ls, marker=mk, markersize=4, linewidth=1.5, label=name)
    # whole-clip UniQuery4R at 2000 frames: out of memory (test/T02_uq_whole)
    axes[0].axhline(GPU_GIB, color=MUTED, linewidth=0.8, linestyle=(0, (2, 2)))
    axes[0].text(520, GPU_GIB + 3, "GPU capacity", fontsize=6.5, color=INK2)
    axes[0].plot([2000], [GPU_GIB], marker="x", color="#eb6834", markersize=7, markeredgewidth=1.8, linestyle="none")
    axes[0].annotate("out of memory", (2000, GPU_GIB), xytext=(1430, 112), fontsize=6.5, color=INK2,
                     arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.6))
    axes[0].set_ylabel("peak GPU memory (GiB)", fontsize=7.5, color=INK)
    axes[1].set_ylabel("time per clip (s)", fontsize=7.5, color=INK)
    axes[1].set_yscale("log")
    for ax in axes:
        style(ax)
        ax.set_xlabel("video length (frames)", fontsize=7.5, color=INK)
        ax.set_xticks([500, 1000, 2000])
    axes[0].set_ylim(0, 150)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    fig.savefig(out / "efficiency.pdf", bbox_inches="tight")
    plt.close(fig)
    derived["efficiency_po_test"] = d


def error_share(out: Path, derived: dict):
    """Point-frame share and EPE share per state, pooled over all point-frames of a set (UniQuery4R memory windows)."""
    sets = ["po_test500", "po_test1000", "po_test2000", "dr_test300", "adt300", "pstudio150"]
    res = {}
    for method, runs in (("uq_memwin", {s: ("T02_uq_memwin" if s == "po_test2000" else "T01_uq_memwin") for s in sets}),
                         ("uq_whole", {s: "T01_uq_whole" for s in sets if s != "po_test2000"}),
                         ("od_memwin", {s: ("T02_od_memwin" if s == "po_test2000" else "T01_od_memwin") for s in sets}),
                         ("point4d", {s: ("T02_point4d" if s == "po_test2000" else "T01_point4d") for s in sets})):
        res[method] = {}
        for s, run in runs.items():
            per = metrics(run, s)["per_sequence"]
            n = {st: sum(p["strat"][st]["n"] for p in per.values()) for st, _ in STATES}
            e = {st: sum(p["strat"][st]["EPE"] * p["strat"][st]["n"] for p in per.values() if p["strat"][st]["n"])
                 for st, _ in STATES}
            res[method][s] = {"frac_pointframes": {k: v / sum(n.values()) for k, v in n.items()},
                              "frac_epe": {k: v / sum(e.values()) for k, v in e.items()}}
    derived["error_share"] = res
    fig, ax = plt.subplots(figsize=(3.3, 2.2))
    x = np.arange(len(sets))
    w = 0.36
    for j, (key, off, hatch) in enumerate((("frac_pointframes", -w / 2 - 0.01, None), ("frac_epe", w / 2 + 0.01, None))):
        bottom = np.zeros(len(sets))
        for st, c in STATES:
            v = np.array([res["uq_memwin"][s][key][st] for s in sets])
            ax.bar(x + off, v, w, bottom=bottom, color=c, edgecolor=SURF, linewidth=1.0,
                   label=st.replace("_", "-") if j == 0 else None)
            bottom += v
    for i in range(len(sets)):
        ax.text(x[i] - w / 2 - 0.01, 1.02, "pts", ha="center", fontsize=5.5, color=INK2)
        ax.text(x[i] + w / 2 + 0.01, 1.02, "err", ha="center", fontsize=5.5, color=INK2)
    ax.set_xticks(x, [SETS[s][0] for s in sets], fontsize=6.5, rotation=20)
    ax.set_ylabel("share", fontsize=7.5, color=INK)
    ax.set_ylim(0, 1.08)
    style(ax)
    ax.legend(fontsize=6, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.22))
    fig.tight_layout()
    fig.savefig(out / "error_share.pdf", bbox_inches="tight")
    plt.close(fig)


def aligned(run, s, seq, root=None):
    """Prediction of `run` on clip `seq` after the protocol's single global median-norm scale, and the GT."""
    _, gdir, T = SETS[s]
    g = tapvid_npz.load(f"{gdir}/{seq}.npz", T)
    pr = np.load((root or R) / run / "pred" / s / f"{seq}.npz")
    gt = g.tracks_ref0[:, pr["query_idx"]]
    pred = pr["traj"].astype(np.float64)
    valid = np.isfinite(gt).all(-1) & np.isfinite(pred).all(-1)
    sc = median_scale(np.nan_to_num(pred), np.nan_to_num(gt), valid)
    return sc * pred, gt, valid


def failure(out: Path, derived: dict):
    s = "adt300"
    a, b = metrics("T01_uq_memwin", s)["per_sequence"], metrics("T01_uq_whole", s)["per_sequence"]
    gap = {k: b[k]["all"]["APD"] - a[k]["all"]["APD"] for k in a if k in b}
    worst = max(gap, key=gap.get)
    fig, ax = plt.subplots(figsize=(3.3, 1.9))
    curves = {}
    for name, run, c, ls in (("UniQuery4R whole clip", "T01_uq_whole", "#eb6834", "--"),
                             ("UniQuery4R + memory windows", "T01_uq_memwin", "#2a78d6", "-")):
        p, g, v = aligned(run, s, worst)
        e = np.where(v, np.linalg.norm(p - g, axis=-1), np.nan)
        curve = np.nanmean(e, axis=1)
        curves[name] = curve.tolist()
        ax.plot(np.arange(len(curve)), curve, color=c, linestyle=ls, linewidth=1.5, label=name)
    for t in range(32, len(curve), 32):
        ax.axvline(t, color=GRID, linewidth=0.6, zorder=0)
    ax.set_xlabel("frame (block boundaries every 32 frames)", fontsize=7, color=INK)
    ax.set_ylabel("mean 3D error (m)", fontsize=7, color=INK)
    style(ax)
    ax.legend(fontsize=6, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout()
    fig.savefig(out / "failure.pdf", bbox_inches="tight")
    plt.close(fig)
    derived["failure"] = {"set": s, "clip": worst, "apd_whole": b[worst]["all"]["APD"], "apd_memwin": a[worst]["all"]["APD"],
                          "rule": "largest APD(whole) - APD(memory windows) over the 49 ADT clips"}


def pareto(out: Path, derived: dict):
    """APD vs time per clip (log) for every inference strategy on the confirmatory DR-late-600 set (single column; PO-1000
    is in the teaser, the PO-1000 points are still written to derived.json)."""
    model_col = {"UQ": "#2a78d6", "OD": "#eb6834", "4RC": "#8a5cd1", "P4D": "#1baf7a"}
    strat_mk = {"whole": "s", "memwin": "o", "uniform": "*", "official": "v", "nomem": "D"}
    pts = {"po_test1000": [("UQ", "whole", "T01_uq_whole"), ("UQ", "memwin", "T01_uq_memwin"), ("UQ", "nomem", "T01_uq_fixed_mem0"),
                           ("UQ", "uniform", "T05_uq_uniform64"), ("OD", "official", "T01_od_official"),
                           ("OD", "nomem", "T01b_od_fixed_mem0"), ("OD", "memwin", "T01_od_memwin"),
                           ("OD", "uniform", "T03_od_uniform32"), ("4RC", "memwin", "T10_4rc_memwin"),
                           ("4RC", "uniform", "T10_4rc_uniform"), ("P4D", "official", "T01_point4d")],
           "drlate600": [("UQ", "whole", "T04_uq/whole"), ("UQ", "memwin", "T04_uq/memwin"), ("UQ", "uniform", "T04_uq/uniform64"),
                         ("OD", "official", "T04_od/official"), ("OD", "memwin", "T04_od/memwin"),
                         ("OD", "uniform", "T04_od/uniform32"), ("4RC", "whole", "T10_4rc_whole_a"),
                         ("4RC", "memwin", "T10_4rc_memwin"), ("4RC", "uniform", "T10_4rc_uniform"),
                         ("P4D", "official", "T04_uq/point4d")]}
    labels = {"whole": "whole clip", "memwin": "memory windows", "uniform": "uniform-K + interp.",
              "official": "official chunked mode", "nomem": "windows, no memory"}
    fig, ax0 = plt.subplots(1, 1, figsize=(3.35, 2.3))
    d = {}
    for key, title in (("po_test1000", "PO-1000 (seen)"), ("drlate600", "DR-late-600 (confirmatory)")):
        d[key] = []
        ax = ax0 if key == "drlate600" else None
        for model, strat, run in pts[key]:
            m = metrics(run, key)["summary"]
            d[key].append({"model": model, "strategy": strat, "sec": m["mean_seconds"], "APD": m["APD"]})
            if ax is None:
                continue
            ax.scatter(m["mean_seconds"], m["APD"], color=model_col[model], marker=strat_mk[strat],
                       s=60 if strat == "uniform" else 30, edgecolor=SURF, linewidth=0.8, zorder=3)
    ax0.set_xscale("log")
    ax0.set_xlabel("time per 600-frame clip (s, log)", fontsize=7, color=INK)
    style(ax0)
    ax0.set_ylabel("APD, DR-late-600 (confirmatory)", fontsize=7, color=INK)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, marker="o", linestyle="none", markersize=5, label=m) for m, c in
         (("UniQuery4R", model_col["UQ"]), ("OpenD4RT", model_col["OD"]), ("4RC", model_col["4RC"]),
          ("Point4D", model_col["P4D"]))]
    h += [Line2D([], [], color=INK2, marker=mk, linestyle="none", markersize=5, label=labels[k]) for k, mk in strat_mk.items()]
    fig.legend(handles=h, loc="upper center", ncol=3, fontsize=5.5, frameon=False, bbox_to_anchor=(0.55, 1.2),
               handletextpad=0.2, columnspacing=0.6)
    fig.tight_layout()
    fig.savefig(out / "pareto.pdf", bbox_inches="tight")
    plt.close(fig)
    derived["pareto"] = d


def ksweep(out: Path, derived: dict):
    """APD of uniform-K vs K (log2) for both models, memory windows as horizontal reference, and the ground-truth
    interpolation oracle (same APD axis; no model)."""
    fine = json.loads((R / "T06_fine" / "fine.json").read_text())
    sets = [("po_test1000", "PO-1000"), ("po_test2000", "PO-2000"), ("drlate600", "DR-late-600")]
    uq_run = lambda K, s: ({"drlate600": "T04_uq/uniform64"}.get(s, "T05_uq_uniform64") if K == 64 else f"T06_ksweep_uq/K{K}")
    od_run = lambda K, s: ({"drlate600": "T04_od/uniform32"}.get(s, "T03_od_uniform32") if K == 32 else f"T06_ksweep_od/K{K}")
    mw = {"uq": {"po_test1000": "T01_uq_memwin", "po_test2000": "T02_uq_memwin", "drlate600": "T04_uq/memwin"},
          "od": {"po_test1000": "T01_od_memwin", "po_test2000": "T02_od_memwin", "drlate600": "T04_od/memwin"}}
    fig, axes = plt.subplots(1, 3, figsize=(4.4, 1.6))  # one column of the paper (rescaled ~0.75)
    d = {}
    for ax, (s, title) in zip(axes, sets):
        Ku, Ko, Kg = [8, 16, 32, 64, 128, 256], [8, 16, 32], [8, 16, 32, 64, 128]
        yu = [metrics(uq_run(K, s), s)["summary"]["APD"] for K in Ku]
        yo = [metrics(od_run(K, s), s)["summary"]["APD"] for K in Ko]
        yg = [fine[s]["oracle"][f"K{K}"]["all@std"] for K in Kg]
        wu, wo = (metrics(mw[m][s], s)["summary"]["APD"] for m in ("uq", "od"))
        ax.plot(Kg, yg, color=MUTED, linestyle=":", marker=".", linewidth=1.2, label="GT interpolation (no model)")
        ax.plot(Ku, yu, color="#2a78d6", marker="*", linewidth=1.5, label="UniQuery4R uniform-K")
        ax.axhline(wu, color="#2a78d6", linestyle="--", linewidth=1.0, label="UniQuery4R MemWin")
        ax.plot(Ko, yo, color="#eb6834", marker="*", linewidth=1.5, label="OpenD4RT uniform-K")
        ax.axhline(wo, color="#eb6834", linestyle="--", linewidth=1.0, label="OpenD4RT MemWin")
        ax.set_xscale("log", base=2)
        ax.set_xticks(Ku, [str(k) if k in (8, 32, 128) else "" for k in Ku])
        ax.set_title(title, fontsize=8.5, color=INK, pad=2)
        ax.set_xlabel("K", fontsize=8, color=INK, labelpad=1)
        style(ax)
        ax.tick_params(labelsize=7, pad=1.5)
        d[s] = {"uq_uniform": dict(zip(Ku, yu)), "od_uniform": dict(zip(Ko, yo)), "oracle": dict(zip(Kg, yg)),
                "uq_windows": wu, "od_windows": wo}
    axes[0].set_ylabel("APD", fontsize=8, color=INK, labelpad=1)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.22),
               columnspacing=1.0, handlelength=1.8)
    fig.tight_layout(w_pad=0.4)
    fig.savefig(out / "ksweep.pdf", bbox_inches="tight")
    plt.close(fig)
    derived["ksweep"] = d


MISS = "#d03b3b"


def clip_tracks(s, seq, runs, n_points=40):
    """Ground truth and predictions (T13r regenerations, after the global scale) of 40 dynamic tracks (path > 0.5 m,
    seed 0) on one clip, projected with the ground-truth cameras; 3D error per point-frame."""
    T = SETS[s][2]
    g = tapvid_npz.load(f"{SETS[s][1]}/{seq}.npz", T)
    preds = {run: aligned(run, s, seq, PRED / "T13r")[0] for run in runs}
    qi = np.load(PRED / "T13r" / runs[0] / "pred" / s / f"{seq}.npz")["query_idx"]
    gt = g.tracks_ref0[:, qi]
    vis = g.visibility[:, qi]
    path = np.nansum(np.linalg.norm(np.diff(gt, axis=0), axis=-1), axis=0)
    dyn = np.nonzero(path > 0.5)[0]
    pick = np.sort(np.random.default_rng(0).choice(dyn, size=min(n_points, len(dyn)), replace=False))

    def uv_of(X):
        Xc = np.einsum("tij,tnj->tni", g.w2c[:, :3, :3], X) + g.w2c[:, None, :3, 3]
        uv = np.einsum("tij,tnj->tni", g.K_t, Xc)
        return np.where(Xc[..., 2:3] > 1e-6, uv[..., :2] / np.maximum(uv[..., 2:3], 1e-9), np.nan)

    # a projection hides errors along the viewing ray, so each predicted point is later marked hit (< 0.3 m in 3D,
    # one of the APD thresholds) or miss
    return dict(g=g, pick=pick, n_dyn=int(len(dyn)), vis=vis[:, pick], uv_gt=uv_of(gt[:, pick]),
                uv_p={run: uv_of(preds[run][:, pick]) for run in runs},
                err={run: np.linalg.norm(preds[run][:, pick] - gt[:, pick], axis=-1) for run in runs})


def track_panel(ax, ct, run, t, c, trail=40, fs=5, unit=" < 0.3 m", thr=0.3):
    """One frame (brightened for display) with the last `trail` frames of each visible track of `run`, ground truth as
    white rings, predictions as dots (3D error < 0.3 m) or crosses. Returns (hits, visible)."""
    g, uv_gt, uvp, err = ct["g"], ct["uv_gt"], ct["uv_p"][run], ct["err"][run]
    ax.imshow(np.clip((g.video[t] / 255.0) ** 0.6, 0, 1))
    on = ct["vis"][t] & np.isfinite(uv_gt[t]).all(-1)
    lo = max(0, t - trail)
    for i in np.nonzero(on)[0]:
        tr = uvp[lo:t + 1, i]
        ax.plot(tr[:, 0], tr[:, 1], color=c, linewidth=0.6, alpha=0.8)
    ax.scatter(uv_gt[t, on, 0], uv_gt[t, on, 1], s=8, facecolor="none", edgecolor="white", linewidth=0.5)
    hit = on & (err[t] < thr)
    miss = on & ~(err[t] < thr)
    ax.scatter(uvp[t, hit, 0], uvp[t, hit, 1], s=5, color=c, edgecolor="white", linewidth=0.2)
    ax.scatter(uvp[t, miss, 0], uvp[t, miss, 1], s=9, color=MISS, marker="x", linewidth=0.7)
    H, W = g.video.shape[1:3]
    ax.set_xlim(0, W), ax.set_ylim(H, 0)
    ax.set_xticks([]), ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    box = dict(facecolor="black", alpha=0.35, edgecolor="none", pad=0.6)
    ax.text(0.02, 0.96, f"t = {t}", transform=ax.transAxes, fontsize=fs, color="white", va="top", bbox=box)
    ax.text(0.98, 0.96, f"{hit.sum()}/{on.sum()}{unit}", transform=ax.transAxes, fontsize=fs, color="white", va="top",
            ha="right", bbox=box)
    return int(hit.sum()), int(on.sum())


def teaser(out: Path, derived: dict):
    """Page-1 figure. Left: one PointOdyssey-1000 clip, tracks of UniQuery4R whole clip (every frame encoded),
    UniQuery4R uniform-64 (64 frames, interpolated) and Point4D chunk-and-chain, projected with the ground-truth
    cameras after the protocol's global scale; ground-truth positions as white rings. Above: which frames each strategy
    encodes. Right: APD vs time per clip on PO-1000 for every query model (logged metrics, as the pareto figure)."""
    s, T = "po_test1000", 1000
    rows = [("UniQuery4R\nwhole clip", "T01_uq_whole", "#eb6834"), ("UniQuery4R\nuniform-64", "T05_uq_uniform64", "#2a78d6"),
            ("Point4D\nchunk-and-\nchain", "T01_point4d", "#1baf7a")]
    a, b = (metrics(r, s)["per_sequence"] for r in ("T05_uq_uniform64", "T01_uq_whole"))
    diff = sorted((a[k]["all"]["APD"] - b[k]["all"]["APD"], k) for k in a)
    seq = diff[len(diff) // 2][1]
    ct = clip_tracks(s, seq, [run for _, run, _ in rows])
    pick, dyn = ct["pick"], ct["n_dyn"]
    cols = [250, 500, 750, 999]
    fig = plt.figure(figsize=(6.9, 2.6))
    gs = fig.add_gridspec(len(rows) + 1, len(cols) + 1, width_ratios=[1] * len(cols) + [1.6],
                          height_ratios=[0.34] + [1] * len(rows), wspace=0.035, hspace=0.05)
    # timeline: frames each strategy encodes
    axt = fig.add_subplot(gs[0, :len(cols)])
    axt.set_xlim(0, T), axt.set_ylim(-0.1, 1.5)
    axt.add_patch(plt.Rectangle((0, 0.8), T, 0.5, color="#eb6834", linewidth=0))
    for k in np.unique(np.linspace(0, T - 1, 64).round()):
        axt.add_patch(plt.Rectangle((k - 1.8, 0.1), 3.6, 0.5, color="#2a78d6", linewidth=0))
    axt.text(6, 1.05, f"whole clip: all {T} frames encoded together", fontsize=5.3, color="white", va="center")
    for t in cols:
        axt.annotate("", xy=(t, -0.12), xytext=(t, 0.08), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.5,
                                                                           mutation_scale=4))
    axt.text(0, 1.62, f"PointOdyssey test clip, {T} frames. Ticks: frames encoded by uniform-64. "
             "White ring: ground truth; x: 3D error > 0.3 m", fontsize=5.3, color=INK2, va="bottom")
    axt.axis("off")
    hits = {}
    for r, (name, run, c) in enumerate(rows):
        for j, t in enumerate(cols):
            ax = fig.add_subplot(gs[r + 1, j])
            hits[(run, t)] = track_panel(ax, ct, run, t, c)
            if j == 0:
                apd = metrics(run, s)["per_sequence"][seq]["all"]["APD"]
                sec = metrics(run, s)["summary"]["mean_seconds"]
                ax.text(-0.05, 0.5, f"{name}\n\nAPD {apd:.2f}\n{sec:.0f} s" if sec >= 10 else
                        f"{name}\n\nAPD {apd:.2f}\n{sec:.1f} s", transform=ax.transAxes, fontsize=5.2, color=INK,
                        ha="right", va="center", linespacing=1.15)
                ax.add_patch(plt.Rectangle((-0.025, 0), 0.012, 1, transform=ax.transAxes, color=c, clip_on=False))
    # APD vs time per clip, PO-1000, every query model: dense strategy -> uniform-K
    axp = fig.add_subplot(gs[1:, len(cols)])
    model_col = {"UniQuery4R": "#2a78d6", "OpenD4RT": "#eb6834", "4RC": "#8a5cd1", "Point4D": "#1baf7a"}
    pairs = [("UniQuery4R", "T01_uq_whole", "whole clip", "T05_uq_uniform64"),
             ("UniQuery4R", "T01_uq_memwin", "memory windows", None),
             ("OpenD4RT", "T01_od_memwin", "memory windows", "T03_od_uniform32"),
             ("4RC", "T10_4rc_memwin", "memory windows", "T10_4rc_uniform")]
    d = []
    for model, dense, dname, uni in pairs:
        md = metrics(dense, s)["summary"]
        axp.scatter(md["mean_seconds"], md["APD"], color=model_col[model], marker="s" if dname == "whole clip" else "o",
                    s=22, edgecolor=SURF, linewidth=0.8, zorder=3)
        d.append({"model": model, "strategy": dname, "sec": md["mean_seconds"], "APD": md["APD"]})
        if uni:
            mu = metrics(uni, s)["summary"]
            axp.scatter(mu["mean_seconds"], mu["APD"], color=model_col[model], marker="*", s=70, edgecolor=SURF,
                        linewidth=0.8, zorder=4)
            axp.annotate("", xy=(mu["mean_seconds"], mu["APD"]), xytext=(md["mean_seconds"], md["APD"]),
                         arrowprops=dict(arrowstyle="->", color=model_col[model], linewidth=0.8, shrinkA=4, shrinkB=5))
            d.append({"model": model, "strategy": "uniform", "sec": mu["mean_seconds"], "APD": mu["APD"]})
    mp = metrics("T01_point4d", s)["summary"]
    axp.scatter(mp["mean_seconds"], mp["APD"], color=model_col["Point4D"], marker="v", s=24, edgecolor=SURF,
                linewidth=0.8, zorder=3)
    d.append({"model": "Point4D", "strategy": "official", "sec": mp["mean_seconds"], "APD": mp["APD"]})
    axp.set_xscale("log")
    style(axp)
    axp.tick_params(labelsize=5.5)
    axp.yaxis.tick_right(), axp.yaxis.set_label_position("right")
    axp.set_xlabel("time per 1000-frame clip (s, log)", fontsize=6, color=INK)
    axp.set_ylabel("APD, PO-1000 (13 clips)", fontsize=6, color=INK)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, marker="o", linestyle="none", markersize=3.5, label=m) for m, c in model_col.items()]
    h += [Line2D([], [], color=INK2, marker=mk, linestyle="none", markersize=ms, label=lab) for mk, ms, lab in
          (("*", 6, "uniform-K"), ("o", 3.5, "memory windows"), ("s", 3.5, "whole clip"), ("v", 3.5, "official"))]
    axp.legend(handles=h, fontsize=4.8, frameon=False, loc="lower left", ncol=2, handletextpad=0.2,
               columnspacing=0.5, borderaxespad=0.2, bbox_to_anchor=(0.0, 0.37))
    uw, uu = (metrics(r, s)["summary"] for r in ("T01_uq_whole", "T05_uq_uniform64"))
    axp.text(np.sqrt(uw["mean_seconds"] * uu["mean_seconds"]), min(uw["APD"], uu["APD"]) - 0.022,
             f"{uw['mean_seconds'] / uu['mean_seconds']:.0f}x faster,\nAPD {uu['APD'] - uw['APD']:+.3f}", fontsize=5.3,
             color=INK, ha="center", linespacing=1.1)
    fig.savefig(out / "teaser.pdf", bbox_inches="tight")
    fig.savefig(out / "teaser.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    derived["teaser"] = {"set": s, "clip": seq, "rule": "median (uniform-64 - whole clip) APD over the PO-1000 clips",
                         "diff": diff[len(diff) // 2][0], "frames": cols, "points": pick.tolist(),
                         "n_dynamic_candidates": dyn, "plot": d,
                         "hits_0.3m": {f"{r}@{t}": v for (r, t), v in hits.items()}}


# Page-1 figure since 2026-11-06 (MemWin storyline). Runs as in paper_tables (STRATS, T32_RUNS, T32_CHUNK) and t25.RUNS,
# so every value equals a table entry: Tab. main (nine sets), Tab. hot3d / supp_t32 (HOT3D-Long).
TEASER_SETS = [("po_test500", "PO-500"), ("po_test1000", "PO-1000"), ("po_test2000", "PO-2000"), ("dr_test300", "DR-300"),
               ("drlate600", "DR-late-600"), ("adt300", "ADT-300"), ("adtlong1000", "ADT-long-1000"),
               ("adtlong2000", "ADT-long-2000"), ("pstudio150", "PStudio-150"), ("hot3d500", "HOT3D-500"),
               ("hot3d1000", "HOT3D-1000")]
TEASER_PAIRS = {  # model: (official run per set, MemWin run per set); default runs under None
    "OpenD4RT": ({None: "T01_od_official", "po_test2000": "T02_od_official", "drlate600": "T04_od/official",
                  "adtlong1000": "T08_od_official/od_official", "adtlong2000": "T08_od_official/od_official",
                  "hot3d500": "R5_od/anchor", "hot3d1000": "R5_od/anchor"},
                 {None: "T01_od_memwin", "po_test2000": "T02_od_memwin", "drlate600": "T04_od/memwin",
                  "adtlong1000": "T08_od/od_memwin", "adtlong2000": "T08_od/od_memwin",
                  "hot3d500": "R5_od/windows", "hot3d1000": "R5_od/windows"}),
    "Point4D": ({None: "T01_point4d", "po_test2000": "T02_point4d", "drlate600": "T04_uq/point4d",
                 "adtlong1000": "T08_point4d/point4d", "adtlong2000": "T08_point4d/point4d",
                 "hot3d500": "R5_p4d/official", "hot3d1000": "R5_p4d/official"},
                {"po_test500": "T32_test_2/memwin", "po_test1000": "T32_test_3/memwin", "po_test2000": "T32_test_1/memwin",
                 "dr_test300": "T32_test_4/memwin", "adt300": "T32_test_4/memwin", "pstudio150": "T32_test_4/memwin",
                 "drlate600": "T32_test_3/memwin", "adtlong1000": "T32_test_3/memwin", "adtlong2000": "T32_test_2/memwin",
                 "hot3d500": "T32_test_1/memwin", "hot3d1000": "T32_test_2/memwin"}),
}
MODEL_COL = {"UniQuery4R": "#2a78d6", "OpenD4RT": "#eb6834", "4RC": "#8a5cd1", "Point4D": "#1baf7a"}


def teaser_memwin(out: Path, derived: dict):
    """Page-1 figure. Left, middle: APD of the official long-video mode (triangle) and of MemWin (dot) of OpenD4RT and
    Point4D on every test set, arrow official -> MemWin. Right: APD vs time per clip on PO-1000 for every model and
    strategy (logged metrics, times as in Tab. main), arrows official -> MemWin. Metrics only, no prediction file."""
    from matplotlib.lines import Line2D
    fig = plt.figure(figsize=(6.9, 2.55))  # page budget: main text must end on p. 8
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.3], wspace=0.13)
    y = np.arange(len(TEASER_SETS))[::-1]
    d = {}
    for k, (model, (off, mw)) in enumerate(TEASER_PAIRS.items()):
        ax = fig.add_subplot(gs[0, k])
        c = MODEL_COL[model]
        d[model] = {}
        for yi, (s, _) in zip(y, TEASER_SETS):
            a = metrics(off.get(s, off.get(None)), s)["summary"]["APD"]
            b = metrics(mw.get(s, mw.get(None)), s)["summary"]["APD"]
            d[model][s] = {"official": a, "memwin": b}
            if abs(b - a) >= 0.02:  # shorter arrows render as a bare head; the two markers show the difference
                ax.annotate("", xy=(b, yi), xytext=(a, yi),
                            arrowprops=dict(arrowstyle="-|>", color=c, lw=0.9, shrinkA=2.5, shrinkB=3, mutation_scale=6))
            ax.scatter([a], [yi], marker="v", s=16, facecolor=SURF, edgecolor=c, linewidth=0.9, zorder=3)
            ax.scatter([b], [yi], marker="o", s=16, color=c, edgecolor=SURF, linewidth=0.6, zorder=4)
        top = max(d[model], key=lambda s: d[model][s]["memwin"] - d[model][s]["official"])
        for yi, (s_, _) in zip(y, TEASER_SETS):  # every gain as a direct label, the largest in bold
            g = d[model][s_]["memwin"] - d[model][s_]["official"]
            lab = "0.00" if abs(g) < 0.005 else f"{g:+.2f}"
            ax.text(max(d[model][s_]["memwin"], d[model][s_]["official"]) + 0.03, yi, lab, fontsize=5.0, color=INK,
                    va="center", fontweight="bold" if s_ == top else "normal")
        ax.axhline(5.5, color=MUTED, linewidth=0.5, linestyle=(0, (2, 2)))   # synthetic sets above, real below
        style(ax)
        ax.grid(True, axis="x", color=GRID, linewidth=0.5), ax.grid(False, axis="y")
        ax.set_xlim(0, 1.0), ax.set_ylim(-0.6, len(TEASER_SETS) - 0.4)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", ".25", ".5", ".75", "1"])
        ax.set_yticks(y, [n for _, n in TEASER_SETS] if k == 0 else [])
        ax.tick_params(labelsize=5.5, length=2, pad=1.5)
        ax.set_xlabel("APD", fontsize=6, color=INK, labelpad=1)
        official = "anchor clip" if model == "OpenD4RT" else "chunk-and-chain"
        ax.set_title(f"{model}: {official} → MemWin", fontsize=6.3, color=INK, pad=3)
        if k == 0:
            ax.text(0.015, 5.62, "synthetic", fontsize=4.8, color=INK2, ha="left", va="bottom")
            ax.text(0.015, 5.38, "real", fontsize=4.8, color=INK2, ha="left", va="top")
    # APD vs time per clip on PO-1000, every model; arrows official -> MemWin
    s = "po_test1000"
    axp = fig.add_subplot(gs[0, 2])
    pts = [("UniQuery4R", "whole", "T01_uq_whole"), ("UniQuery4R", "memwin", "T01_uq_memwin"),
           ("UniQuery4R", "uniform", "T05_uq_uniform64"), ("OpenD4RT", "official", "T01_od_official"),
           ("OpenD4RT", "memwin", "T01_od_memwin"), ("OpenD4RT", "uniform", "T03_od_uniform32"),
           ("4RC", "memwin", "T10_4rc_memwin"), ("4RC", "uniform", "T10_4rc_uniform"),
           ("Point4D", "official", "T01_point4d"), ("Point4D", "memwin", "T32_test_3/memwin"),
           ("Point4D", "uniform", "T12_point4d_uniform48")]
    mk = {"official": ("v", 22), "memwin": ("o", 22), "whole": ("s", 18), "uniform": ("*", 60)}
    xy = {}
    for model, st, run in pts:
        m = metrics(run, s)["summary"]
        xy[(model, st)] = (m["mean_seconds"], m["APD"])
        face = SURF if st == "official" else MODEL_COL[model]
        axp.scatter(*xy[(model, st)], marker=mk[st][0], s=mk[st][1], facecolor=face, edgecolor=MODEL_COL[model]
                    if st == "official" else SURF, linewidth=0.9 if st == "official" else 0.7, zorder=4)
    for model in ("OpenD4RT", "Point4D"):
        axp.annotate("", xy=xy[(model, "memwin")], xytext=xy[(model, "official")],
                     arrowprops=dict(arrowstyle="-|>", color=MODEL_COL[model], lw=0.9, shrinkA=4, shrinkB=4,
                                     mutation_scale=6))
    axp.set_xscale("log")
    axp.set_xlim(0.6, 600)  # keeps the 10^0 label clear of the middle panel's last tick label
    style(axp)
    axp.tick_params(labelsize=5.5, length=2, pad=1.5)
    axp.yaxis.tick_right(), axp.yaxis.set_label_position("right")
    axp.set_xlabel("time per 1000-frame clip (s, log)", fontsize=6, color=INK, labelpad=1)
    axp.set_ylabel("APD, PO-1000 (13 clips)", fontsize=6, color=INK)
    axp.set_title("Accuracy vs. time, all models", fontsize=6.3, color=INK, pad=3)
    h = [Line2D([], [], color=c, marker="o", linestyle="none", markersize=3.5, label=m) for m, c in MODEL_COL.items()]
    h += [Line2D([], [], color=INK2, marker="v", markerfacecolor=SURF, linestyle="none", markersize=3.5,
                 label="official mode"),
          Line2D([], [], color=INK2, marker="o", linestyle="none", markersize=3.5, label="MemWin (online)"),
          Line2D([], [], color=INK2, marker="s", linestyle="none", markersize=3.2, label="whole clip"),
          Line2D([], [], color=INK2, marker="*", linestyle="none", markersize=6, label="uniform-K (offline)")]
    axp.legend(handles=h, fontsize=4.8, frameon=False, loc="lower left", ncol=2, handletextpad=0.2,
               columnspacing=0.6, borderaxespad=0.2)
    fig.savefig(out / "teaser_memwin.pdf", bbox_inches="tight")
    fig.savefig(out / "teaser_memwin.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    gains = {m: {s: v["memwin"] - v["official"] for s, v in dd.items()} for m, dd in d.items()}
    derived["teaser_memwin"] = {"apd": d, "gain": gains, "po1000_time_apd": {f"{m} {st}": v for (m, st), v in xy.items()},
                                "n_improved": {m: sum(g > 0 for g in gs_.values()) for m, gs_ in gains.items()}}


def qual_tracks(out: Path, derived: dict, name, s, gdir, T, rows, cols, figsize=(3.35, 2.3), n_points=30):
    """Point4D's chunk-and-chain mode vs Point4D + MemWin drawn on one clip. rows: (label, logged run, run holding the
    predictions, colour). Rules fixed in code: the clip with the median per-clip APD difference (MemWin - chunk-and-chain,
    logged metrics) over the set; up to n_points strong tracks (maximum displacement >= 10 cm from frame 0, Sec. 3.4), sampled
    with seed 0. Predictions after the protocol's global scale, projected with the ground-truth cameras; dots: 3D error
    below 0.3 m (an APD threshold, as in the former teaser), crosses: farther; lines: the last 20 frames."""
    a, b = (metrics(r, s)["per_sequence"] for _, r, _, _ in rows)
    diff = sorted((b[k]["all"]["APD"] - a[k]["all"]["APD"], k) for k in a if k in b)
    seq = diff[len(diff) // 2][1]
    g = tapvid_npz.load(f"{gdir}/{seq}.npz", T)
    preds, qi = {}, None
    for _, _, prun, _ in rows:
        pr = np.load(PRED / prun / "pred" / s / f"{seq}.npz")
        assert qi is None or np.array_equal(qi, pr["query_idx"])
        qi = pr["query_idx"]
        gt = g.tracks_ref0[:, qi]
        pred = pr["traj"].astype(np.float64)
        valid = np.isfinite(gt).all(-1) & np.isfinite(pred).all(-1)
        preds[prun] = median_scale(np.nan_to_num(pred), np.nan_to_num(gt), valid) * pred
    gt = g.tracks_ref0[:, qi]
    vis = g.visibility[:, qi]
    disp = np.nanmax(np.linalg.norm(gt - gt[:1], axis=-1), axis=0)
    strong = np.nonzero(disp >= 0.10)[0]
    pick = np.sort(np.random.default_rng(0).choice(strong, size=min(n_points, len(strong)), replace=False))

    def uv_of(X):
        Xc = np.einsum("tij,tnj->tni", g.w2c[:, :3, :3], X) + g.w2c[:, None, :3, 3]
        uv = np.einsum("tij,tnj->tni", g.K_t, Xc)
        return np.where(Xc[..., 2:3] > 1e-6, uv[..., :2] / np.maximum(uv[..., 2:3], 1e-9), np.nan)

    ct = dict(g=g, vis=vis[:, pick], uv_gt=uv_of(gt[:, pick]),
              uv_p={prun: uv_of(preds[prun][:, pick]) for _, _, prun, _ in rows},
              err={prun: np.linalg.norm(preds[prun][:, pick] - gt[:, pick], axis=-1) for _, _, prun, _ in rows})
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(len(rows), len(cols), wspace=0.03, hspace=0.04)
    hits = {}
    for r, (label, run, prun, c) in enumerate(rows):
        for j, t in enumerate(cols):
            ax = fig.add_subplot(gs[r, j])
            hits[f"{prun}@{t}"] = track_panel(ax, ct, prun, t, c, trail=20, fs=4.6, unit=" < 0.3 m", thr=0.3)
            if j == 0:
                apd = metrics(run, s)["per_sequence"][seq]["all"]["APD"]
                ax.text(-0.05, 0.5, f"{label}\n\nAPD {apd:.2f}", transform=ax.transAxes, fontsize=5.2, color=INK,
                        ha="right", va="center", linespacing=1.15)
                ax.add_patch(plt.Rectangle((-0.025, 0), 0.012, 1, transform=ax.transAxes, color=c, clip_on=False))
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(out / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    on = vis[:, strong]
    derived[name] = {"set": s, "clip": seq, "rule": "median per-clip APD(MemWin) - APD(chunk-and-chain) over the set "
                     "(logged metrics)", "diff": diff[len(diff) // 2][0], "n_clips": len(diff), "frames": cols,
                     "n_strong": int(len(strong)), "points": pick.tolist(), "hits_0.3m": hits,
                     "apd_logged": {run: metrics(run, s)["per_sequence"][seq]["all"]["APD"] for _, run, _, _ in rows},
                     "hit_rate_0.3m_visible_strong": {prun: float(np.mean(np.linalg.norm(preds[prun][:, strong] - gt[:, strong],
                                                      axis=-1)[on] < 0.3)) for _, _, prun, _ in rows}}


def qual_hot3d(out: Path, derived: dict):
    """Tried first for the main text (2026-11-06) and not used: on the median HOT3D-1000 clip both modes reach almost
    no strong track within 0.3 m (3% / 8% of visible point-frames), so the panels show crosses only."""
    qual_tracks(out, derived, "qual_hot3d", "hot3d1000", "data/hot3d/T1000", 1000,
                [("Point4D\nchunk-and-\nchain", "R5_p4d/official", "R5_p4d/official", "#eda100"),
                 ("Point4D\n+ MemWin", "T32_test_2/memwin", "T32_test_2/memwin", "#1baf7a")], [333, 666, 999])


def qual_po2000(out: Path, derived: dict):
    """Main-text qualitative figure on PO-2000. The chunk-and-chain predictions of the logged run (test/T02_point4d) were
    on the lost server; test/Q01_p4d_po2000_regen regenerated them for the selected clip (its per-clip APD is checked
    against the logged value in derived.json)."""
    qual_tracks(out, derived, "qual_po2000", "po_test2000", "data/po_long/test_T2000", 2000,
                [("Point4D\nchunk-and-\nchain", "T02_point4d", "Q01_p4d_po2000_regen", "#eda100"),
                 ("Point4D\n+ MemWin", "T32_test_1/memwin", "T32_test_1/memwin", "#1baf7a")], [666, 1333, 1999],
                figsize=(3.35, 1.45), n_points=40)
    m = metrics("Q01_p4d_po2000_regen", "po_test2000") if (R / "Q01_p4d_po2000_regen").exists() else \
        json.loads((PRED / "Q01_p4d_po2000_regen" / "metrics_po_test2000.json").read_text())
    clip = derived["qual_po2000"]["clip"]
    derived["qual_po2000"]["apd_regenerated"] = m["per_sequence"][clip]["all"]["APD"]


def interp(out: Path, derived: dict):
    """F3: APD of ground-truth tracks kept at K evenly spaced frames and linearly interpolated (no model) vs K, every set
    (T06_fine, T08_C1_oracle); right: share of tracks that 32-frame interpolation misses by >= 5 cm on average
    (analysis/hard_counts, T08_stats)."""
    fine = json.loads((R / "T06_fine" / "fine.json").read_text())
    fine.update(json.loads((R / "T08_C1_oracle" / "fine.json").read_text()))
    hc = json.loads((R.parent / "analysis" / "hard_counts" / "hard_counts.json").read_text())
    adt = json.loads((R / "T08_stats" / "hard_tracks.json").read_text())
    for key in adt:
        c = adt[key]["counts"].values()
        hc[key] = {"K32": {"tracks": sum(x["tracks"] for x in c), "ge5cm": sum(x["ge5cm"] for x in c)}}
    # family hue (PO: ordinal blue ramp by length), line style within a family
    sets = [("po_test500", "PO-500", "#86b6ef", "-"), ("po_test1000", "PO-1000", "#2a78d6", "-"),
            ("po_test2000", "PO-2000", "#104281", "-"), ("drlate600", "DR-late-600", "#eda100", "--"),
            ("dr_test300", "DR-300", "#eda100", "-"), ("adt300", "ADT-300", "#8a5cd1", "-"),
            ("adtlong1000", "ADT-long-1000", "#8a5cd1", "--"), ("adtlong2000", "ADT-long-2000", "#8a5cd1", ":"),
            ("pstudio150", "PStudio-150", "#1baf7a", "-")]
    Ks = [8, 16, 32, 64, 128]
    fig, (ax, axb) = plt.subplots(1, 2, figsize=(3.35, 1.8), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.08))
    d = {}
    for key, name, c, ls in sets:
        y = [fine[key]["oracle"][f"K{K}"]["all@std"] for K in Ks]
        ax.plot(Ks, y, color=c, linestyle=ls, linewidth=1.2, marker=".", markersize=3, label=name)
        h = hc[key]["K32"]
        d[key] = {"oracle_all@std": dict(zip(Ks, y)), "tracks": h["tracks"], "ge5cm_K32": h["ge5cm"]}
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ks, [str(k) for k in Ks])
    ax.set_xlabel("K (frames kept)", fontsize=6.5, color=INK)
    ax.set_ylabel("APD of interpolated ground truth", fontsize=6.5, color=INK)
    style(ax)
    ax.tick_params(labelsize=5.5)
    ax.text(10, 1.004, "DR, ADT, PStudio", fontsize=5.3, color=INK2, va="bottom")
    ax.text(120, 0.85, "PointOdyssey", fontsize=5.3, color=INK2, ha="right")
    ax.set_ylim(0.77, 1.03)
    # share of tracks missed by >= 5 cm at K = 32
    order = sets[::-1]
    ypos = np.arange(len(order))
    share = [100 * d[k]["ge5cm_K32"] / d[k]["tracks"] for k, *_ in order]
    axb.barh(ypos, share, color=[c for _, _, c, _ in order], height=0.65)
    for yy, (k, name, *_), v in zip(ypos, order, share):
        axb.text(v + 1.5, yy, f"{d[k]['ge5cm_K32']:,}/{d[k]['tracks']:,}", fontsize=4.6, color=INK, va="center")
    axb.set_yticks(ypos, [name for _, name, *_ in order])
    axb.yaxis.tick_right()
    axb.set_xlim(0, 80)
    axb.set_xlabel("% of tracks missed\nby $\\geq$5 cm at K=32", fontsize=6.5, color=INK)
    style(axb)
    axb.grid(False, axis="y")
    axb.tick_params(axis="x", labelsize=5.5)
    axb.tick_params(axis="y", length=0, labelsize=5)
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, fontsize=5, frameon=False, bbox_to_anchor=(0.5, 1.1),
               handlelength=2.6, columnspacing=0.8)
    fig.savefig(out / "interp.pdf", bbox_inches="tight")
    plt.close(fig)
    derived["interp"] = d


def gallery(out: Path, derived: dict):
    """Supplementary: tracks drawn as in the teaser on four clips chosen by rule from the per-sequence APD difference
    d = uniform-64 - dense (UniQuery4R): PO-1000 min d and max d (dense = whole clip), PO-2000 min d (dense = memory
    windows; whole clip runs out of memory), DR-300 median d (dense = whole clip). Rows: dense, uniform-64, Point4D
    chunk-and-chain; columns: frames T/3, 2T/3, T-1."""
    cases = [("po_test1000", "T01_uq_whole", "whole clip", "T01_point4d", "min"),
             ("po_test1000", "T01_uq_whole", "whole clip", "T01_point4d", "max"),
             ("po_test2000", "T02_uq_memwin", "memory windows", "T02_point4d", "min"),
             ("dr_test300", "T01_uq_whole", "whole clip", "T01_point4d", "median")]
    fig = plt.figure(figsize=(6.9, 4.8))
    outer = fig.add_gridspec(2, 2, wspace=0.3, hspace=0.2)
    d = []
    for n, (s, dense, dname, p4d, rule) in enumerate(cases):
        a, b = (metrics(r, s)["per_sequence"] for r in ("T05_uq_uniform64", dense))
        diff = sorted((a[k]["all"]["APD"] - b[k]["all"]["APD"], k) for k in a if k in b)
        dv, seq = {"min": diff[0], "max": diff[-1], "median": diff[len(diff) // 2]}[rule]
        rows = [(f"UQ {dname}", dense, "#eb6834"), ("UQ uniform-64", "T05_uq_uniform64", "#2a78d6"),
                ("Point4D chunk-\nand-chain", p4d, "#1baf7a")]
        ct = clip_tracks(s, seq, [r for _, r, _ in rows])
        T = SETS[s][2]
        cols = [T // 3, 2 * T // 3, T - 1]
        inner = outer[n // 2, n % 2].subgridspec(3, 3, wspace=0.03, hspace=0.04)
        hits = {}
        for r, (name, run, c) in enumerate(rows):
            for j, t in enumerate(cols):
                ax = fig.add_subplot(inner[r, j])
                hits[f"{run}@{t}"] = track_panel(ax, ct, run, t, c, fs=4.3, unit="")
                if j == 0:
                    apd = metrics(run, s)["per_sequence"][seq]["all"]["APD"]
                    ax.text(-0.05, 0.5, f"{name}\nAPD {apd:.2f}", transform=ax.transAxes, fontsize=4.8, color=INK,
                            ha="right", va="center", linespacing=1.15)
                    ax.add_patch(plt.Rectangle((-0.03, 0), 0.015, 1, transform=ax.transAxes, color=c, clip_on=False))
                if r == 0 and j == 1:
                    ax.set_title(f"({'abcd'[n]}) {SETS[s][0]}, {seq}\nAPD uniform-64 $-$ {dname}: {dv:+.3f} "
                                 f"({rule} over {len(diff)} clips)", fontsize=5.5, color=INK, pad=3, linespacing=1.2)
        d.append({"set": s, "clip": seq, "rule": rule, "diff": dv, "frames": cols, "points": ct["pick"].tolist(),
                  "hits_0.3m": hits})
    fig.savefig(out / "gallery.pdf", bbox_inches="tight")
    fig.savefig(out / "gallery.png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    derived["gallery"] = d


def hard_example(out: Path, derived: dict):
    """Supplementary: one hard track (ground-truth interpolation from 32 evenly spaced frames misses it by >= 5 cm on
    average, as Tab. hard) of UniQuery4R memory windows and uniform-64 on PO-2000. Rules: the clip with the median
    per-clip difference of hard-track APD (memory windows - uniform-64); in it, the hard track with the median
    interpolation error; shown over the 200 frames centred on that track's largest interpolation error."""
    from ff3d.eval.hard_tracks import apd_of, oracle
    s, T = "po_test2000", 2000
    runs = [("UQ memory windows", "T02_uq_memwin", "#eb6834", "-"), ("UQ uniform-64", "T05_uq_uniform64", "#2a78d6", "-")]
    seqs = sorted(f.stem for f in (PRED / "T13r" / runs[1][1] / "pred" / s).glob("*.npz"))
    per = []
    for q in seqs:
        pw, gt, v = aligned(runs[0][1], s, q, PRED / "T13r")
        pu = aligned(runs[1][1], s, q, PRED / "T13r")[0]
        oe = np.where(v, np.linalg.norm(oracle(gt, 32) - gt, axis=-1), np.nan)
        hard = np.nan_to_num(np.nanmean(oe, axis=0)) >= 0.05
        e = {k: np.where(v, np.linalg.norm(p - gt, axis=-1), np.nan)[:, hard] for k, p in (("w", pw), ("u", pu))}
        per.append((apd_of(e["w"]) - apd_of(e["u"]), q, int(hard.sum())))
    per.sort()
    dv, seq, n_hard = per[len(per) // 2]
    g = tapvid_npz.load(f"{SETS[s][1]}/{seq}.npz", T)
    preds = {run: aligned(run, s, seq, PRED / "T13r")[0] for _, run, _, _ in runs}
    qi = np.load(PRED / "T13r" / runs[1][1] / "pred" / s / f"{seq}.npz")["query_idx"]
    gt = g.tracks_ref0[:, qi].astype(np.float64)
    gi = oracle(gt, 32)
    oe = np.linalg.norm(gi - gt, axis=-1)
    m = np.nanmean(oe, axis=0)
    hard = np.nonzero(np.nan_to_num(m) >= 0.05)[0]
    i = hard[np.argsort(m[hard])[len(hard) // 2]]
    c = int(np.nanargmax(oe[:, i]))
    lo = int(np.clip(c - 100, 0, T - 200))
    t = np.arange(lo, lo + 200)
    ax_k = int(np.argmax(np.nanmax(gt[t, i], 0) - np.nanmin(gt[t, i], 0)))

    fig = plt.figure(figsize=(6.9, 2.3))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.55], wspace=0.22, hspace=0.12)
    axi = fig.add_subplot(gs[:, 0])
    axi.imshow(np.clip((g.video[c] / 255.0) ** 0.6, 0, 1))

    def uv_of(X):
        Xc = np.einsum("tij,tj->ti", g.w2c[t, :3, :3], X) + g.w2c[t, :3, 3]
        uv = np.einsum("tij,tj->ti", g.K_t[t], Xc)
        return np.where(Xc[:, 2:3] > 1e-6, uv[:, :2] / np.maximum(uv[:, 2:3], 1e-9), np.nan)
    # every curve projected with each frame's own true camera, so the drawn path is the image-space path
    axi.plot(*uv_of(gt[t, i]).T, color="white", linewidth=1.4, label="ground truth")
    axi.plot(*uv_of(gi[t, i]).T, color=MUTED, linewidth=1.0, linestyle=":", label="GT from 32 frames")
    for name, run, col, ls in runs:
        axi.plot(*uv_of(preds[run][t, i]).T, color=col, linewidth=1.0, linestyle=ls)
    # zoom on the drawn paths (their bounding box, 30 % margin, at least 1/3 of the frame width, frame aspect ratio)
    H, W = g.video.shape[1:3]
    P = np.concatenate([uv_of(gt[t, i]), uv_of(gi[t, i])] + [uv_of(preds[run][t, i]) for _, run, _, _ in runs])
    P = P[np.isfinite(P).all(1)]
    cx, cy = P.mean(0)
    hw = max(1.3 * (P[:, 0].max() - P[:, 0].min()) / 2, 1.3 * (P[:, 1].max() - P[:, 1].min()) / 2 * W / H, W / 6)
    hh = hw * H / W
    cx, cy = np.clip(cx, hw, W - hw), np.clip(cy, hh, H - hh)
    axi.set_xlim(cx - hw, cx + hw), axi.set_ylim(cy + hh, cy - hh), axi.set_xticks([]), axi.set_yticks([])
    for sp in axi.spines.values():
        sp.set_visible(False)
    axi.text(0.02, 0.97, f"t = {c}; paths over t = {lo}-{lo + 199}", transform=axi.transAxes, fontsize=5.5,
             color="white", va="top", bbox=dict(facecolor="black", alpha=0.35, edgecolor="none", pad=0.6))
    ax1, ax2 = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    ax1.plot(t, gt[t, i, ax_k], color=INK, linewidth=1.4, label="ground truth")
    ax1.plot(t, gi[t, i, ax_k], color=MUTED, linewidth=1.0, linestyle=":", label="ground truth from 32 frames")
    errs = {}
    for name, run, col, ls in runs:
        ax1.plot(t, preds[run][t, i, ax_k], color=col, linewidth=1.0, linestyle=ls, label=name)
        e = np.linalg.norm(preds[run][:, i] - gt[:, i], axis=-1)
        errs[run] = float(np.nanmean(e))
        ax2.plot(t, e[t], color=col, linewidth=1.0, linestyle=ls)
    ax2.plot(t, oe[t, i], color=MUTED, linewidth=1.0, linestyle=":")
    k32 = np.unique(np.linspace(0, T - 1, 32).round().astype(int))
    k64 = np.unique(np.linspace(0, T - 1, 64).round().astype(int))
    for ax in (ax1, ax2):
        style(ax)
        for f in k64[(k64 >= lo) & (k64 < lo + 200)]:
            ax.axvline(f, color="#2a78d6", linewidth=0.5, alpha=0.35, zorder=0)
        for f in k32[(k32 >= lo) & (k32 < lo + 200)]:
            ax.axvline(f, color=MUTED, linewidth=0.8, linestyle=":", zorder=0)
        ax.set_xlim(lo, lo + 199)
    ax1.set_xticklabels([])
    ax1.set_ylabel(f"{'xyz'[ax_k]} (m)", fontsize=7, color=INK)
    ax2.set_ylabel("3D error (m)", fontsize=7, color=INK)
    ax2.set_xlabel("frame (blue: uniform-64 frames; dotted: the 32 reference frames)", fontsize=6.5, color=INK)
    ax1.legend(fontsize=5.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4)
    fig.savefig(out / "hard_example.pdf", bbox_inches="tight")
    fig.savefig(out / "hard_example.png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    derived["hard_example"] = {"set": s, "clip": seq, "hard_tracks": n_hard, "hard_apd_memwin_minus_uniform": dv,
                               "per_clip": [(d, q, n) for d, q, n in per], "track": int(i), "frames": [lo, lo + 199],
                               "interp_err_mean": float(m[i]), "pred_err_mean": errs,
                               "rule": "median clip by hard-track APD(memory windows - uniform-64); median hard track by "
                                       "interpolation error; 200 frames centred on its largest interpolation error"}


def scale_drift(out: Path, derived: dict):
    """Supplementary (F2): per-frame scale of the prediction after the protocol's single global scale, r_t = median over
    points of |X_gt| / |X_pred| (positions in the frame-0 camera); 1 = consistent with the global scale. OpenD4RT anchor
    clip / memory windows / uniform-32 and Point4D chunk-and-chain on PO-1000. (a) the clip with the median per-clip APD
    difference uniform-32 - anchor clip; (b) median over the 13 clips of |log2 r_t|."""
    s, T = "po_test1000", 1000
    runs = [("OD anchor clip", "T01_od_official", "#eda100", "--"), ("OD memory windows", "T01_od_memwin", "#1baf7a", "-"),
            ("OD uniform-32", "T03_od_uniform32", "#2a78d6", "-"), ("Point4D chunk-and-chain", "T01_point4d", "#e87ba4", ":")]
    a, b = (metrics(r, s)["per_sequence"] for r in ("T03_od_uniform32", "T01_od_official"))
    diff = sorted((a[k]["all"]["APD"] - b[k]["all"]["APD"], k) for k in a if k in b)
    dv, seq = diff[len(diff) // 2]
    ratio = {run: {} for _, run, _, _ in runs}
    for _, q in diff:
        for _, run, _, _ in runs:
            p, gt, v = aligned(run, s, q, PRED / "T13r")
            num, den = np.linalg.norm(gt, axis=-1), np.linalg.norm(p, axis=-1)
            r = np.where(v & (den > 1e-9), num / np.maximum(den, 1e-9), np.nan)
            ratio[run][q] = np.nanmedian(r, axis=1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.0), gridspec_kw={"wspace": 0.25})
    t = np.arange(T)
    out_d = {}
    for name, run, col, ls in runs:
        ax1.plot(t, np.log2(ratio[run][seq]), color=col, linestyle=ls, linewidth=1.0, label=name)
        med = np.nanmedian(np.abs(np.log2(np.stack(list(ratio[run].values())))), axis=0)
        sm = np.convolve(np.nan_to_num(med), np.ones(21) / 21, mode="same")   # 21-frame moving average, display only
        ax2.plot(t[10:-10], sm[10:-10], color=col, linestyle=ls, linewidth=1.0)
        out_d[run] = {"clip_abs_log2_mean": float(np.nanmean(np.abs(np.log2(ratio[run][seq])))),
                      "all_abs_log2_mean": float(np.nanmean(med))}
    for ax in (ax1, ax2):
        style(ax)
        ax.set_xlabel("frame", fontsize=7, color=INK)
        ax.set_xlim(0, T - 1)
    ax1.axhline(0, color=INK2, linewidth=0.6)
    ax1.set_ylabel(r"$\log_2$ per-frame scale $r_t$", fontsize=7, color=INK)
    ax2.set_ylabel(r"median $|\log_2 r_t|$ over 13 clips", fontsize=7, color=INK)
    ax1.set_title(f"(a) {seq} (median clip)", fontsize=7, color=INK)
    ax2.set_title("(b) all PO-1000 clips", fontsize=7, color=INK)
    ax1.legend(fontsize=5.5, frameon=False, loc="lower center", bbox_to_anchor=(1.1, 1.12), ncol=4)
    fig.savefig(out / "scale_drift.pdf", bbox_inches="tight")
    fig.savefig(out / "scale_drift.png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    derived["scale_drift"] = {"set": s, "clip": seq, "apd_uniform32_minus_anchor": dv, "per_run": out_d,
                              "rule": "median clip by APD(uniform-32) - APD(anchor clip)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", default="runs/test", help="run directory (results/runs/test holds the logged metrics)")
    ap.add_argument("--pred-root", default="runs/test", help="run directory holding pred/*.npz (teaser)")
    ap.add_argument("--only", nargs="*", default=None, help="figure functions to run (default: all)")
    args = ap.parse_args()
    global R, PRED
    R, PRED = Path(args.root), Path(args.pred_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    derived = {}
    for f in (efficiency, error_share, failure, pareto, ksweep, teaser, teaser_memwin, qual_hot3d, qual_po2000, interp, gallery,
              hard_example, scale_drift):
        if args.only and f.__name__ not in args.only:
            continue
        f(out, derived)
        print("done", f.__name__, flush=True)
    (out / "derived.json").write_text(json.dumps(derived, indent=1))
    if args.only:
        return
    es = derived["error_share"]
    for m in es:
        print(m, {s: round(v["frac_epe"]["out_of_frame"], 3) for s, v in es[m].items()},
              "| oof point-frames", {s: round(v["frac_pointframes"]["out_of_frame"], 3) for s, v in es[m].items()})
    print(json.dumps({k: derived[k] for k in ("failure",)}, indent=1))


if __name__ == "__main__":
    main()
