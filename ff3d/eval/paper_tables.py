"""Supplementary LaTeX tables generated from logged artifacts only (no hand-copied numbers).

  python -m ff3d.eval.paper_tables --out <dir>   # writes supp_full.tex, supp_head.tex, v2_*.tex, supp_*.tex (T06/T07)

supp_full.tex: every test method x set — APD, EPE, Survival, dynamic-point APD, and APD / EPE per visibility state.
supp_head.tex: the E05 visibility/uncertainty head (config A, seeds 0/1/2) vs. calibrated baselines on every test set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

R = Path("runs/test")
SETS = [("po_test500", "PO-500"), ("po_test1000", "PO-1000"), ("po_test2000", "PO-2000"), ("dr_test300", "DR-300"),
        ("adt300", "ADT-300"), ("pstudio150", "PStudio-150")]
METHODS = [("Point4D", {"po_test2000": "T02_point4d"}, "T01_point4d"),
           ("OD anchor clip", {"po_test2000": "T02_od_official"}, "T01_od_official"),
           ("OD windows, no mem.", {"po_test2000": None}, "T01b_od_fixed_mem0"),
           ("OD memory windows", {"po_test2000": "T02_od_memwin"}, "T01_od_memwin"),
           ("UQ whole clip", {"po_test2000": None}, "T01_uq_whole"),
           ("UQ windows, no mem.", {"po_test2000": "T02_uq_fixed_mem0"}, "T01_uq_fixed_mem0"),
           ("UQ memory windows", {"po_test2000": "T02_uq_memwin"}, "T01_uq_memwin"),
           ("UQ uniform-64", {}, "T05_uq_uniform64"),          # T13c: uniform-K rows with every metric
           ("OD uniform-32", {}, "T03_od_uniform32"),
           ("OD-48 uniform-48", {}, "T12_od48_uniform48"),
           ("P4D uniform-48", {}, "T12_point4d_uniform48")]


def f3(x):
    return "--" if x is None or x != x else f"{x:.3f}"


def full_table() -> str:
    rows = []
    for key, name in SETS:
        rows.append(f"\\midrule\n\\multicolumn{{11}}{{l}}{{\\textit{{{name}}}}} \\\\")
        for mname, special, default in METHODS:
            run = special.get(key, default)
            if run is None:
                note = "out of memory" if (mname == "UQ whole clip" and key == "po_test2000") else "not run"
                rows.append(f"{mname} & \\multicolumn{{10}}{{c}}{{{note}}} \\\\")
                continue
            m = json.loads((R / run / f"metrics_{key}.json").read_text())["summary"]
            g = lambda k: m.get(k)
            rows.append(" & ".join([mname, f3(g("APD")), f3(g("EPE")), f3(g("Survival")), f3(g("APD_dyn")),
                                    f3(g("APD_visible")), f3(g("APD_occluded")), f3(g("APD_out_of_frame")),
                                    f3(g("EPE_visible")), f3(g("EPE_occluded")), f3(g("EPE_out_of_frame"))]) + " \\\\")
    return ("\\begin{table*}[p]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n"
            "\\begin{adjustbox}{max totalheight=0.9\\textheight, max width=\\textwidth}\n"
            "\\begin{tabular}{l cccc ccc ccc}\n\\toprule\n"
            " & & & & & \\multicolumn{3}{c}{APD$\\uparrow$ by state} & \\multicolumn{3}{c}{EPE$\\downarrow$ by state} \\\\\n"
            "Method & APD$\\uparrow$ & EPE$\\downarrow$ & Surv.$\\uparrow$ & APD dyn.$\\uparrow$ & vis. & occ. & out & vis. & occ. & out \\\\\n"
            + "\n".join(rows) +
            "\n\\bottomrule\n\\end{tabular}\n\\end{adjustbox}\n"
            "\\caption{\\textbf{All test metrics}. UQ = UniQuery4R, OD = OpenD4RT."
            " ``dyn.'': points whose ground-truth path is longer than 1\\,cm. States: visible, occluded inside the image,"
            " out of frame; same global scale as the all-point metrics. OD windows without memory were run on the five"
            " main sets only.}\n\\label{tab:supp_full}\n\\end{table*}\n")


def f2_table() -> str:
    """T13d: where the gap between OpenD4RT's anchor clip and uniform-32 comes from, per set: per-segment scale
    oracle (T03), scale registration without memory, memory windows. Share = part of the gap anchor -> uniform-32."""
    orc = json.loads((R / "T03_oracle_scale" / "oracle_od.json").read_text())
    rows = []
    for key, name in SETS:
        if key not in orc:
            continue
        a = summary("T01_od_official", key)["APD"]
        o = orc[key]["T01_od_official"]["APD_oracle_seg_scale"]
        m0 = summary("T01b_od_fixed_mem0", key)["APD"]
        mw = summary("T01_od_memwin", key)["APD"]
        u = summary("T03_od_uniform32", key)["APD"]
        gap = u - a
        sh = lambda x: f"{100 * x / gap:.0f}\\%" if abs(gap) > 1e-9 else "--"
        rows.append(f"{name} & {a:.3f} & {o:.3f} & {m0:.3f} & {mw:.3f} & {u:.3f} & {sh(o - a)} & {sh(m0 - a)} &"
                    f" {sh(mw - m0)} \\\\")
    return ("\\begin{table*}[t]\n\\centering\n\\footnotesize\n\\begin{tabular}{l ccccc ccc}\n\\toprule\n"
            " & \\multicolumn{5}{c}{APD$\\uparrow$} & \\multicolumn{3}{c}{share of the gap anchor $\\to$ uniform-32} \\\\\n"
            "Set & anchor clip & + seg.\\ scale oracle & windows, no mem. & memory windows & uniform-32 & scale oracle &"
            " scale reg. & memory \\\\\n\\midrule\n" + "\n".join(rows) +
            "\n\\bottomrule\n\\end{tabular}\n"
            "\\caption{\\textbf{Where OpenD4RT's long-video gap comes from, per set} ("
            "post hoc). Seg.\\ scale oracle: the anchor-clip output with each 23-frame segment rescaled to the ground"
            " truth. Windows, no mem.: our windows with frame 0 as the anchor and no memory keyframes (T01b)."
            " Shares: oracle $-$ anchor, no-memory windows $-$ anchor, memory windows $-$ no-memory windows, each over"
            " uniform-32 $-$ anchor.}\n\\label{tab:supp_f2}\n\\end{table*}\n")


def head_table() -> str:
    rows = []
    for key, name in SETS:
        if key == "po_test2000":
            continue
        e = {h: json.loads((R / "T01_head" / f"eval_{key}_{h}.json").read_text()) for h in ("A", "A_seed1", "A_seed2")}
        a = e["A"]
        hs = [e[h]["uncertainty"]["head"]["all"] for h in e]
        vis = [e[h]["visibility"]["head_AUROC_visible"] for h in e]
        u = a["uncertainty"]
        raw, rawname = a["visibility"]["best_raw_AUROC_visible"]
        rows.append(" & ".join([
            name,
            f"{vis[0]:.3f} ({min(vis):.3f}--{max(vis):.3f})", f"{raw:.3f}",
            f"{hs[0]['NLL']:.3f}", f"{u['raw_c3d']['all']['NLL']:.3f}", f"{u['ensemble']['all']['NLL']:.3f}",
            f"{hs[0]['cov90']:.3f} ({min(h['cov90'] for h in hs):.3f}--{max(h['cov90'] for h in hs):.3f})",
            f"{u['raw_c3d']['all']['cov90']:.3f}",
            f"{hs[0]['AUSE']:.4f}", f"{u['raw_c3d']['all']['AUSE']:.4f}"]) + " \\\\")
    return ("\\begin{table*}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3.5pt}\n"
            "\\begin{tabular}{l cc ccc cc cc}\n\\toprule\n"
            " & \\multicolumn{2}{c}{AUROC visible$\\uparrow$} & \\multicolumn{3}{c}{Laplace NLL$\\downarrow$} &"
            " \\multicolumn{2}{c}{90\\% coverage} & \\multicolumn{2}{c}{AUSE$\\downarrow$} \\\\\n"
            "Set & head (seeds) & best raw & head & B2 & B3 & head (seeds) & B2 & head & B2 \\\\\n\\midrule\n"
            + "\n".join(rows) +
            "\n\\bottomrule\n\\end{tabular}\n"
            "\\caption{\\textbf{Visibility / uncertainty head on the test sets}."
            " Head: E05 configuration A, selected on PO-valA with seed 0; the range over seeds 0--2 in parentheses."
            " B2: raw warp3d confidence with a log-linear scale fitted on PO-valA; B3: spread of a second pass with block"
            " boundaries offset by 16 frames, calibrated on PO-valA. Pre-registered bands for 90\\% coverage: [0.85, 0.95]"
            " in-domain, [0.80, 0.97] on ADT / PStudio.}\n\\label{tab:supp_head}\n\\end{table*}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", default="runs/test", help="run directory (results/runs/test holds every logged run)")
    args = ap.parse_args()
    global R
    R = Path(args.root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "supp_full.tex").write_text(full_table())
    (out / "supp_head.tex").write_text(head_table())
    if (R / "T03_oracle_scale" / "oracle_od.json").exists():
        (out / "supp_f2.tex").write_text(f2_table())
    main_v2_entry(out)
    print("written", out)



# ---- v2 (analysis paper) tables -------------------------------------------------------------------------------
STRATS = [  # name, model, {set: run}, default run (None = not run on that set; "n/r" = not run, memory)
    ("Whole clip", "UQ", {"po_test2000": None, "drlate600": "T04_uq/whole", "adtlong1000": "n/r", "adtlong2000": "n/r"},
     "T01_uq_whole"),
    ("Memory windows", "UQ", {"po_test2000": "T02_uq_memwin", "drlate600": "T04_uq/memwin",
                              "adtlong1000": "T08_uq/uq_memwin", "adtlong2000": "T08_uq/uq_memwin"}, "T01_uq_memwin"),
    ("Uniform-64 + interp.", "UQ", {"drlate600": "T04_uq/uniform64", "adtlong1000": "T08_uq/uq_uniform64",
                                    "adtlong2000": "T08_uq/uq_uniform64"}, "T05_uq_uniform64"),
    ("Anchor clip (official)", "OD", {"po_test2000": "T02_od_official", "drlate600": "T04_od/official",
                                      "adtlong1000": "T08_od_official/od_official",
                                      "adtlong2000": "T08_od_official/od_official"}, "T01_od_official"),
    ("Memory windows", "OD", {"po_test2000": "T02_od_memwin", "drlate600": "T04_od/memwin",
                              "adtlong1000": "T08_od/od_memwin", "adtlong2000": "T08_od/od_memwin"}, "T01_od_memwin"),
    ("Uniform-32 + interp.", "OD", {"drlate600": "T04_od/uniform32", "adtlong1000": "T08_od/od_uniform32",
                                    "adtlong2000": "T08_od/od_uniform32"}, "T03_od_uniform32"),
    ("Uniform-48 + interp.$^\\dagger$", "OD", {"adtlong1000": None, "adtlong2000": None}, "T12_od48_uniform48"),
    ("Chunk-and-chain (official)", "P4D", {"po_test2000": "T02_point4d", "drlate600": "T04_uq/point4d",
                                           "adtlong1000": "T08_point4d/point4d", "adtlong2000": "T08_point4d/point4d"},
     "T01_point4d"),
    ("Uniform-48 + interp.", "P4D", {"adtlong1000": None, "adtlong2000": None}, "T12_point4d_uniform48"),
]
# 4RC (T10): a third query model, pre-registered after the results above; its own rows, not part of P18's count
W4 = {"adt300": "T10_4rc_whole_b", "pstudio150": "T10_4rc_whole_b", "po_test1000": None, "po_test2000": None,
      "adtlong1000": None, "adtlong2000": None}
STRATS_4RC = [("Whole clip", "4RC", W4, "T10_4rc_whole_a"),
              ("Memory windows", "4RC", {}, "T10_4rc_memwin"),
              ("Uniform-128 + interp.", "4RC", {}, "T10_4rc_uniform")]
# T32 (R6, pre-registered 56e4002, gate passed on validation): memory windows ported to Point4D. Kept out of STRATS so
# that P18 and the logged-difference tables of the earlier pre-registrations count exactly the runs they did.
T32_RUNS = {"po_test500": "T32_test_2/memwin", "po_test1000": "T32_test_3/memwin", "po_test2000": "T32_test_1/memwin",
            "dr_test300": "T32_test_4/memwin", "adt300": "T32_test_4/memwin", "pstudio150": "T32_test_4/memwin",
            "drlate600": "T32_test_3/memwin", "adtlong1000": "T32_test_3/memwin", "adtlong2000": "T32_test_2/memwin",
            "hot3d500": "T32_test_1/memwin", "hot3d1000": "T32_test_2/memwin"}
STRATS_T32 = [("Memory windows", "P4D", T32_RUNS, None)]
MW_NAME = "MemWin"  # display name of memory windows in the tables (STRATS names stay the keys of logged records)
DISP = {"Memory windows": f"{MW_NAME} (ours)"}
SETS_V2 = [("po_test500", "PO-500"), ("po_test1000", "PO-1000"), ("po_test2000", "PO-2000"), ("dr_test300", "DR-300"),
           ("adt300", "ADT-300"), ("pstudio150", "PStudio-150"), ("drlate600", "DR-late-600$^\\star$")]
SETS_MAIN = SETS_V2 + [("adtlong1000", "ADT-long-1000$^\\star$"), ("adtlong2000", "ADT-long-2000$^\\star$")]


def summary(run, key):
    f = R / run / f"metrics_{key}.json"
    return json.loads(f.read_text())["summary"] if f.exists() else None


def main_v2() -> str:
    """Tab. main. MemWin rows are shaded; for the models with an official long-video mode (OD, P4D), the more accurate of
    the official mode and MemWin is in bold on each set (both are online, so this is the online comparison)."""
    p4d = [i for i, x in enumerate(STRATS) if x[1] == "P4D"][0]
    t32 = STRATS_T32 if (R / T32_RUNS["po_test1000"] / "metrics_po_test1000.json").exists() else []
    entries = []
    for name, model, special, default in STRATS[:p4d] + STRATS_4RC + STRATS[p4d:p4d + 1] + t32 + STRATS[p4d + 1:]:
        vals, cells = [], []
        for key, _ in SETS_MAIN:
            run = special.get(key, default)
            if run == "n/r":
                vals.append(None), cells.append("n/r")
                continue
            m = summary(run, key) if run else None
            vals.append(m["APD"] if m else None)
            cells.append("OOM" if (run is None and name == "Whole clip") else f3(m["APD"] if m else None))
        tr = special.get("po_test1000", default)
        t = summary(tr, "po_test1000") if tr else None
        entries.append({"model": model, "name": name, "vals": vals, "cells": cells,
                        "time": f"{t['mean_seconds']:.1f} / {t['max_peak_mem_gb']:.1f}" if t else "--"})
    for model in ("OD", "P4D"):
        off = [e for e in entries if e["model"] == model and e["name"].startswith(("Anchor", "Chunk"))]
        mw = [e for e in entries if e["model"] == model and e["name"] == "Memory windows"]
        if not (off and mw):
            continue
        for j in range(len(SETS_MAIN)):
            a, b = off[0]["vals"][j], mw[0]["vals"][j]
            if a is not None and b is not None:
                win = mw[0] if b > a else off[0]
                win["cells"][j] = f"\\textbf{{{win['cells'][j]}}}"
    rows, last = [], None
    for e in entries:
        if e["model"] != last and last is not None:
            rows.append("\\midrule")
        last = e["model"]
        online = "\\checkmark" if e["name"].startswith(("Memory", "Anchor", "Chunk")) else "--"
        shade = "\\rowcolor{memwinrow} " if e["name"] == "Memory windows" else ""
        rows.append(f"{shade}{e['model']} & {DISP.get(e['name'], e['name'])} & {online} & " + " & ".join(e["cells"])
                    + f" & {e['time']} \\\\")
    head = " & ".join(n for _, n in SETS_MAIN)
    return ("\\begin{table*}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n"
            "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{ll c cccccc ccc c}\n\\toprule\n"
            f"Model & Inference strategy & Online & {head} & s / GiB (PO-1000) \\\\\n\\midrule\n" + "\n".join(rows) +
            "\n\\bottomrule\n\\end{tabular}}\n"
            "\\caption{\\textbf{APD of every inference strategy}. UQ = UniQuery4R,"
            " OD = OpenD4RT, P4D = Point4D; 4RC was added, with its configuration and predictions fixed in advance, after"
            " the other results (\\cref{sec:confirm})"
            + ("; so was MemWin for Point4D (\\cref{sec:supp:t32})" if t32 else "") + ". Online: uses only past frames and the current block or clip; the other strategies"
            " need the whole video. $^\\star$Pre-registered sets, never used before, all configurations fixed in advance:"
            " DR-late-600, Dynamic Replica test frames 300--899; ADT-long, 20 unseen real Aria Digital Twin sequences"
            " (\\cref{sec:confirm}). Shaded: MemWin (ours); bold: the more accurate of MemWin and the official mode of the same"
            " model. OOM: out of memory on one 141\\,GB GPU (4RC: above the 95.6\\,GiB of the GPU it was"
            " pre-registered on, from a memory probe at 1000 frames; not run); n/r: not run, about 156\\,GiB needed at 1000 frames."
            " $^\\dagger$OpenD4RT's 48-frame weights. Uniform-$K$: one encoding of $K$ frames spread evenly over the video,"
            " tracks linearly interpolated in time; $K$ chosen on the validation split (48: the clip length of the model)."
            " Time and memory on one data-centre GPU (uniform-48 rows"
            + (" and P4D MemWin" if t32 else "") + ": a second GPU of the same generation; 4RC: a newer"
            " GPU with memory capped at 95.6\\,GiB).}\n\\label{tab:main}\n\\end{table*}\n")


def oracle_v2() -> str:
    io4 = json.loads((R / "T04_interp_oracle" / "interp_oracle.json").read_text())
    io5 = json.loads((R / "T04_stats" / "interp_oracle.json").read_text())
    rows = []
    for key, name in SETS_V2:
        src = io5 if key == "drlate600" else io4
        m = src[key]["mean"]
        rows.append(f"{name} & {m['K32']:.3f} & {m['K64']:.3f} \\\\")
    c1 = R / "T08_C1_oracle" / "fine.json"
    if c1.exists():
        o = json.loads(c1.read_text())
        for key, name in SETS_MAIN[len(SETS_V2):]:
            m = o[key]["oracle"]
            rows.append(f"{name} & {m['K32']['all@std']:.3f} & {m['K64']['all@std']:.3f} \\\\")
    return ("\\begin{table}[t]\n\\centering\n\\footnotesize\n\\begin{tabular}{l cc}\n\\toprule\n"
            "Set & GT interp., $K{=}32$ & $K{=}64$ \\\\\n\\midrule\n" + "\n".join(rows) +
            "\n\\bottomrule\n\\end{tabular}\n"
            "\\caption{\\textbf{Ground-truth interpolation.} APD of ground-truth tracks kept at $K$ evenly"
            " spaced frames and linearly interpolated to all frames (no model involved).}\n\\label{tab:interp}\n\\end{table}\n")


def hard_table() -> str:
    """T09: APD on hard tracks (ground-truth interpolation from 32 frames misses by >= 5 cm) and the
    beyond-interpolation score BI, per strategy and set; best value within each model in bold."""
    h = json.loads((R / "T09_hard_tracks" / "hard_tracks.json").read_text())
    sets = [("po_test500", "PO-500"), ("po_test1000", "PO-1000"), ("po_test2000", "PO-2000"),
            ("drlate600", "DR-late-600$^\\star$")]
    rows_def = [("UQ", "Whole clip", "UQ whole"), ("UQ", "Memory windows", "UQ windows"),
                ("UQ", "Uniform-64 + interp.", "UQ uniform"), ("OD", "Anchor clip (official)", "OD anchor"),
                ("OD", "Memory windows", "OD windows"), ("OD", "Uniform-32 + interp.", "OD uniform"),
                ("P4D", "Chunk-and-chain (official)", "P4D chunk-and-chain")]
    best = {}
    for key, _ in sets:
        s = h[key]["summary"]
        for model in ("UQ", "OD"):
            for met in ("apd_hard_ge5cm", "bi"):
                vals = [s[lab][met] for m, _, lab in rows_def if m == model and lab in s and s[lab][met] is not None]
                best[(key, model, met)] = max(vals) if vals else None
    rows, last = [], None
    for model, name, lab in rows_def:
        if model != last and last is not None:
            rows.append("\\midrule")
        last = model
        cells = []
        for key, _ in sets:
            s = h[key]["summary"].get(lab)
            for met in ("apd_hard_ge5cm", "bi"):
                if s is None or s[met] is None:
                    cells.append("OOM" if lab == "UQ whole" else "--")
                    continue
                v = f"{s[met]:.3f}"
                cells.append(f"\\textbf{{{v}}}" if model != "P4D" and s[met] == best[(key, model, met)] else v)
        rows.append(f"{model} & {DISP.get(name, name)} & " + " & ".join(cells) + " \\\\")
    frac = []
    for key, name in sets:
        c = h[key]["counts"].values()
        frac.append(f"{100 * sum(x['ge5cm'] for x in c) / sum(x['tracks'] for x in c):.0f}\\%")
    head1 = " & ".join(f"\\multicolumn{{2}}{{c}}{{{n}}}" for _, n in sets)
    head2 = " & ".join(["hard & BI"] * len(sets))
    return ("\\begin{table*}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n"
            "\\begin{tabular}{ll cccccccc}\n\\toprule\n"
            f" & & {head1} \\\\\nModel & Inference strategy & {head2} \\\\\n\\midrule\n" + "\n".join(rows) +
            "\n\\bottomrule\n\\end{tabular}\n"
            "\\caption{\\textbf{Where interpolation fails}. \\emph{hard}: APD on the"
            " tracks that ground-truth linear interpolation from 32 evenly spaced frames misses by 5\\,cm or more on"
            f" average ({', '.join(frac)} of the tracks; DR-300, ADT-300 and PStudio-150 have 4, 1 and 0 such tracks{adt_hard_note()})."
            " \\emph{BI} (beyond interpolation): among the point-frames where that interpolation errs by more than a"
            " threshold, the fraction a strategy gets within it, averaged over the APD thresholds. Means over"
            " sequences; bold: best within a model.}\n\\label{tab:hard}\n\\end{table*}\n")


def adt_hard_note(ref: bool = True) -> str:
    """ADT-long hard-track counts for the hard-table caption (T08 / T09 protocol)."""
    f = R / "T08_stats" / "hard_tracks.json"
    if not f.exists():
        return ""
    h = json.loads(f.read_text())
    cs = [list(h[key]["counts"].values()) for key, _ in SETS_MAIN[len(SETS_V2):]]
    hard = " and ".join(str(sum(x["ge5cm"] for x in c)) for c in cs)
    clips = " and ".join(str(sum(x["ge5cm"] > 0 for x in c)) for c in cs)
    n = sum(x["tracks"] for x in cs[0])
    note = (f"; ADT-long-1000 and -2000 have {hard} of {n:,} (in {clips} of {len(cs[0])} clips), too few for the"
            " pre-registered inclusion rule")
    return note + (" (supplementary \\cref{tab:supp_adtlong})" if ref else "")


def pm(x, d=3):
    return f"{'$+$' if x >= 0 else '$-$'}{abs(x):.{d}f}"


def ci(b):
    lo, hi = b["ci95"]
    return f"{pm(b['mean_diff'])} [{pm(lo, 3)}, {pm(hi, 3)}]"


def confirm_adt_table() -> str:
    """Pre-registered predictions P13-P18, P21, P22 on ADT-long (T08); every outcome is computed from the logged
    files by the rule written in its pre-registration."""
    S = R / "T08_stats"
    o = json.loads((R / "T08_C1_oracle" / "fine.json").read_text())
    bs = {n: json.loads((S / f"{n}.json").read_text())["sets"] for n in
          ("uq_uniform64_vs_memwin", "od_uniform32_vs_memwin", "od_uniform32_vs_anchor", "od_memwin_vs_anchor")}
    h = json.loads((S / "hard_tracks.json").read_text())
    k1, k2 = "adtlong1000", "adtlong2000"
    ok = lambda c: "\\checkmark" if c else "$\\times$"
    rows = []
    a = [o[k]["oracle"]["K32"]["all@std"] for k in (k1, k2)]
    rows.append(f"P13 GT interp.\\ ($K{{=}}32$) $\\geq$ 0.95 & {a[0]:.3f} / {a[1]:.3f} & {ok(min(a) >= 0.95)} \\\\")
    d = o[k2]["oracle"]["K32"]["dyn@0.05"]
    rows.append(f"P14 \\ldots\\ but $<$ 0.90 on dynamic points at 5\\,cm & {d:.3f} (ADT-long-2000) & {ok(d < 0.90)} \\\\")
    u = [bs[n][k]["APD"]["mean_diff"] for n in ("uq_uniform64_vs_memwin", "od_uniform32_vs_memwin") for k in (k1, k2)]
    rows.append("P15 uniform-$K$ $\\geq$ windows $-$.01 & UQ " + " / ".join(pm(x) for x in u[:2]) + "; OD " +
                " / ".join(pm(x) for x in u[2:]) + f" & {ok(min(u) >= -0.01)} \\\\")
    an = [bs[n][k]["APD"] for n in ("od_uniform32_vs_anchor", "od_memwin_vs_anchor") for k in (k1, k2)]
    rows.append("P16 OD anchor clip is weak & uniform $-$ anchor " + " / ".join(pm(x["mean_diff"]) for x in an[:2]) +
                "; windows $-$ anchor " + " / ".join(pm(x["mean_diff"]) for x in an[2:]) +
                f" & {ok(all(x['ci95'][0] > 0 for x in an))} \\\\")
    rows.append("P17 UQ uniform-64 $\\approx$ whole clip & not run (memory) & -- \\\\")
    fails, total = [], 0
    for name, model, special, default in STRATS:
        for k in (k1, k2):
            run = special.get(k, default)
            m = summary(run, k) if run and run != "n/r" else None
            if m is None:
                continue
            total += 1
            if not m["APD_out_of_frame"] < min(m["APD_visible"], m["APD_occluded"]):
                fails.append(model)
    rows.append(f"P18 out-of-frame is the hardest state & holds in {total - len(fails)} of {total} runs; fails for "
                f"all {len(fails)} {'/'.join(sorted(set(fails)))} runs & {ok(not fails)} \\\\")
    b = h[k2]["bootstrap"]
    bi = [b["UQ windows - UQ uniform / bi"], b["OD windows - OD uniform / bi"]]
    rows.append(f"P21 BI: windows $>$ uniform (2000) & UQ {ci(bi[0])}; OD {ci(bi[1])} & "
                f"{ok(all(x['mean_diff'] > 0 for x in bi))} \\\\")
    nh = sum(x["ge5cm"] >= 20 for x in h[k2]["counts"].values())
    rows.append(f"P22 hard APD: windows $>$ uniform & not testable: {nh} of 20 clips have $\\geq$ 20 hard tracks & -- \\\\")
    return ("\\begin{table}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
            "\\begin{tabular}{p{2.7cm} p{4.5cm} c}\n\\toprule\n"
            "Prediction & Measured on ADT-long-1000 / 2000 (paired APD difference) & \\\\\n\\midrule\n" +
            "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
            "\\caption{\\textbf{Pre-registered predictions on real long video} (20"
            " unseen Aria Digital Twin sequences). Paired differences are means over sequences; P21 with 95\\% bootstrap"
            " interval (pre-registered on the point estimate, \\checkmark: the sign holds; both intervals include zero). P17 needed about 156\\,GiB; P22's inclusion rule requires five clips.}\n\\label{tab:confirm_adt}\n"
            "\\end{table}\n")


def supp_adtlong_table() -> str:
    """ADT-long details: APD, APD per visibility state, dynamic points at 0.05 m, BI; plus the uniform-K sweep."""
    fine = json.loads((R / "T08_stats" / "fine.json").read_text())
    h = json.loads((R / "T08_stats" / "hard_tracks.json").read_text())
    k1, k2 = "adtlong1000", "adtlong2000"
    rows_def = [("UQ memory windows", "T08_uq/uq_memwin", "UQ windows", "UQ windows"),
                ("UQ uniform-64", "T08_uq/uq_uniform64", "UQ uniform-64", "UQ uniform"),
                ("OD anchor clip", "T08_od_official/od_official", "OD anchor clip", "OD anchor"),
                ("OD memory windows", "T08_od/od_memwin", "OD windows", "OD windows"),
                ("OD uniform-32", "T08_od/od_uniform32", "OD uniform-32", "OD uniform"),
                ("P4D chunk-and-chain", "T08_point4d/point4d", "Point4D", "P4D chunk-and-chain")]
    rows = []
    for name, run, flab, hlab in rows_def:
        cells = []
        for k in (k1, k2):
            m = summary(run, k)
            cells += [f"{m['APD']:.3f}", f"{m['APD_visible']:.2f} / {m['APD_occluded']:.2f} / {m['APD_out_of_frame']:.2f}",
                      f"{fine[k][flab]['dyn@0.05']:.3f}", f3(h[k]["summary"][hlab]["bi"])]
        rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
    orc = [fine[k]["oracle"]["K32"] for k in (k1, k2)]
    rows.append("\\midrule\nGT interp.\\ $K{=}32$ & " + " & ".join(
        f"{x['all@std']:.3f} & -- & {x['dyn@0.05']:.3f} & --" for x in orc) + " \\\\")
    ks = []
    for model, Ks, ref in (("UQ", (8, 16, 32, 64, 128, 256), "T08_uq/uq_uniform64"), ("OD", (8, 16, 32), "T08_od/od_uniform32")):
        for K in Ks:
            run = ref if K == (64 if model == "UQ" else 32) else f"T08_ksweep/ksweep_{model.lower()}/K{K}"
            m = summary(run, k2)
            ks.append(f"{model} {K}: {f3(m['APD'] if m else None)}")
    head = " & ".join(f"\\multicolumn{{4}}{{c}}{{{n}}}" for n in ("ADT-long-1000", "ADT-long-2000"))
    sub = " & ".join(["APD & vis / occ / out & dyn.\\ 5\\,cm & BI"] * 2)
    return ("\\begin{table*}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
            "\\begin{tabular}{l cccc cccc}\n\\toprule\n"
            f" & {head} \\\\\nStrategy & {sub} \\\\\n\\midrule\n" + "\n".join(rows) +
            "\n\\bottomrule\n\\end{tabular}\n"
            "\\caption{\\textbf{ADT-long in detail}. APD; APD by ground-truth"
            " visibility state; APD on dynamic points (path $>$ 1\\,cm) at 0.05\\,m; beyond-interpolation score BI (mean"
            " over the clips with a valid threshold). Uniform-$K$ sweep on ADT-long-2000 (APD): " + ", ".join(ks) +
            ". Hard tracks (ground-truth interpolation from 32 frames misses by $\\geq$ 5\\,cm)" +
            adt_hard_note(ref=False).replace("; ADT-long-1000 and -2000 have", ": ADT-long-1000 and -2000 have") + ".}\n"
            "\\label{tab:supp_adtlong}\n\\end{table*}\n")


def t10_4rc_table() -> str:
    """4RC paired differences per set (paired bootstrap over sequences, 10k, seed 0): uniform-128 minus memory windows
    on all and on dynamic points, uniform-128 minus whole clip."""
    from ff3d.eval.hard_tracks import bootstrap

    def per(run, key):
        f = R / run / f"metrics_{key}.json"
        return json.loads(f.read_text())["per_sequence"] if f.exists() else None

    def diff(a, b, sub):
        if a is None or b is None:
            return "--"
        q = sorted(set(a) & set(b))
        bt = bootstrap([a[x].get(sub, {}).get("APD", np.nan) - b[x].get(sub, {}).get("APD", np.nan) for x in q])
        return ci(bt) if bt["ci95"] else "--"
    rows = []
    for key, name in SETS_MAIN:
        u, m = per("T10_4rc_uniform", key), per("T10_4rc_memwin", key)
        w = W4.get(key, "T10_4rc_whole_a")
        rows.append(f"{name} & {diff(u, m, 'all')} & {diff(u, m, 'dyn')} & "
                    f"{diff(u, per(w, key), 'all') if w else 'OOM'} \\\\")
    return ("\\begin{table}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{2pt}\n"
            "\\resizebox{\\columnwidth}{!}{%\n\\begin{tabular}{l ccc}\n\\toprule\n"
            " & \\multicolumn{2}{c}{uniform-128 $-$ windows} & uniform-128 $-$ whole \\\\\n"
            "Set & all points & dynamic points & all points \\\\\n\\midrule\n" + "\n".join(rows) +
            "\n\\bottomrule\n\\end{tabular}}\n"
            "\\caption{\\textbf{4RC, pre-registered third query model}: paired APD"
            " differences, mean [95\\% CI] over sequences (10k bootstrap resamples). Memory windows $L{=}16$, $M{=}8$ and"
            " $K{=}128$ selected on validation data. Dynamic: ground-truth path above 1\\,cm (descriptive).}\n"
            "\\label{tab:supp_4rc}\n\\end{table}\n")


def t18_table() -> str:
    """T18 (pre-registered diagnostic): density at a fixed 64-frame span (WorldTrack-64, pooled over 200 clips) and
    uniform-32 against dense strategies at a growing span S (first S frames of PO-1000 / ADT-long-1000)."""
    r = json.loads((R / "T18_stats" / "t18.json").read_text())
    p1 = r["part1"]
    cols = ["K8", "K16", "K32", "K48"]
    dense = {"UQ": "K64 (whole)", "OD": "official", "P4D": "chunk"}
    rows1 = []
    for m in ("UQ", "OD", "P4D"):
        sm = p1[m]["pooled"]["summary"]
        cells = [f"{sm[k]['all@std']:.3f}" if sm.get(k) else "--" for k in cols]
        cells.append(f"{sm[dense[m]]['all@std']:.3f}")
        cells.append(ci(p1[m]["pooled"]["q1"][f"{dense[m]} - K32"]["all@std"]))
        rows1.append(f"{m} & " + " & ".join(cells) + " \\\\")
    p2 = r["part2"]
    combos = [("po1000", "UQ", "whole"), ("po1000", "UQ", "memwin"), ("po1000", "OD", "memwin"),
              ("adtlong1000", "UQ", "whole"), ("adtlong1000", "UQ", "memwin"), ("adtlong1000", "OD", "memwin")]
    rows2 = []
    for S in ("64", "128", "256", "512", "1000"):
        cells = []
        for n, m, lab in combos:
            b = p2[n][m][S]["pairs"].get(f"uniform32 - {lab}")
            cells.append(ci(b["all@std"]) if b and b["all@std"]["ci95"] else "OOM")
        rows2.append(f"{S} & " + " & ".join(cells) + " \\\\")
    q48 = p1["P4D"]["pooled"]["q1"]["K48 - K32"]["all@std"]
    return ("\\begin{table*}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3.5pt}\n"
            "\\begin{tabular}{l cccc c c}\n\\toprule\n"
            "\\multicolumn{7}{l}{(a) Span fixed at 64 frames (WorldTrack-64, 200 clips): APD of uniform-$K$ and of"
            " encoding all 64 frames} \\\\\n"
            "Model & $K{=}8$ & 16 & 32 & 48 & all 64 frames & all 64 $-$ $K{=}32$ \\\\\n\\midrule\n" + "\n".join(rows1) +
            "\n\\bottomrule\n\\end{tabular}\n\n\\vspace{0.6em}\n"
            "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{l ccc ccc}\n\\toprule\n"
            "\\multicolumn{7}{l}{(b) $K{=}32$ fixed, span $S$ growing (first $S$ frames): uniform-32 $-$ dense strategy,"
            " APD} \\\\\n"
            " & \\multicolumn{3}{c}{PO-1000 (13 clips)} & \\multicolumn{3}{c}{ADT-long-1000 (20 clips)} \\\\\n"
            "$S$ & UQ $-$ whole & UQ $-$ windows & OD $-$ windows & UQ $-$ whole & UQ $-$ windows & OD $-$ windows \\\\\n"
            "\\midrule\n" + "\n".join(rows2) + "\n\\bottomrule\n\\end{tabular}}\n"
            "\\caption{\\textbf{Density at a fixed span, span at a fixed density} (pre-registered diagnostic"
            "). Paired bootstrap over clips (10k resamples, 95\\% CI). (a) All 64 frames:"
            " UniQuery4R whole clip, OpenD4RT official windows, Point4D chunk-and-chain; Point4D $K{=}48$ $-$ $K{=}32$:"
            f" {ci(q48)}. (b) OOM: whole clip out of memory at 1000 frames on ADT-long.}}\n"
            "\\label{tab:supp_t18}\n\\end{table*}\n")


def t14_table() -> str:
    """T14 (pre-registered): uniform-K - dense strategy of the same model, scored in each frame's own camera (3D and
    2D, predicted cameras) and in the world frame; camera rotation error of both."""
    r = json.loads((R / "T14_score" / "t14.json").read_text())
    names = {"UQ uniform - UQ windows": ("UQ", "uniform-64 $-$ memory windows"),
             "UQ uniform - UQ whole": ("UQ", "uniform-64 $-$ whole clip"),
             "OD uniform - OD windows": ("OD", "uniform-32 $-$ memory windows"),
             "OD uniform - OD anchor": ("OD", "uniform-32 $-$ anchor clip"),
             "P4D uniform - P4D chunk": ("P4D", "uniform-48 $-$ chunk-and-chain")}
    sets = [("adt300", "ADT-300"), ("adtlong1000", "ADT-long-1000"), ("po_test1000", "PO-1000"),
            ("drlate600", "DR-late-600")]
    rows = []
    for s, lab in sets:
        first = True
        for p, (m, pl) in names.items():
            d = r[s]["pairs"].get(p)
            if not d or d["delta2d_avg"]["ci95"] is None:
                continue
            a, b = p.split(" - ")
            sm = r[s]["summary"]
            cells = [f"{sm[a][k]:.3f} / {sm[b][k]:.3f}" for k in ("delta2d_avg", "apd3d_cam")]
            cells += [ci(d[k]) for k in ("delta2d_avg", "apd3d_cam", "apd3d_cam@0.05", "apd_world")]
            cells.append(f"{sm[a]['rot_err_deg']:.1f} / {sm[b]['rot_err_deg']:.1f}")
            rows.append(f"{lab if first else ''} & {m} {pl} & " + " & ".join(cells) + " \\\\")
            first = False
        rows.append("\\midrule")
    return ("\\begin{table*}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
            "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{l l cc cccc c}\n\\toprule\n"
            " & & \\multicolumn{2}{c}{each frame's camera, uniform / dense} & \\multicolumn{3}{c}{each frame's camera,"
            " difference} & world frame & rotation error ($^\\circ$) \\\\\n"
            "Set & Pair & 2D $<\\delta_\\mathrm{avg}$ & 3D APD & 2D $<\\delta_\\mathrm{avg}$ & 3D APD & 3D APD@0.05\\,m & APD"
            " difference & uniform / dense \\\\\n"
            "\\midrule\n" + "\n".join(rows[:-1]) + "\n\\bottomrule\n\\end{tabular}}\n"
            "\\caption{\\textbf{Uniform-$K$ scored in each frame's own camera} (T14, pre-registered"
            "). Every strategy's tracks mapped into each frame's camera with the model's own predicted"
            " camera (uniform-$K$: cameras interpolated between the encoded frames, as the tracks), one median-norm"
            " scale per sequence; 2D: projection with the true intrinsics, 1--16\\,px at 256-pixel width. Absolute values"
            " (mean over sequences) and differences uniform $-$ dense with paired-bootstrap 95\\% CI (10k resamples). The whole clip is out of memory on"
            " ADT-long; Point4D uniform-48 is not run there (as \\cref{tab:main}).}\n"
            "\\label{tab:supp_t14}\n\\end{table*}\n")


def t17_table() -> str:
    """T17 (pre-registered): motion-adaptive keyframes - uniform-K at the same budget, APD on the nine test sets."""
    r = json.loads((R / "T17_score" / "t17.json").read_text())
    pairs = [("UQ adaptive64 - UQ uniform64", "UQ $K{=}64$"), ("UQ adaptive80 - UQ uniform80", "UQ $K{=}80$"),
             ("OD adaptive32 - OD uniform32", "OD $K{=}32$"), ("OD adaptive48 - OD uniform48", "OD $K{=}48$")]
    rows, means = [], {p: [] for p, _ in pairs}
    for s, lab in SETS_MAIN:
        cells = []
        for p, _ in pairs:
            b = r["sets"][s]["bootstrap"][f"{p} / all"]
            means[p].append(b["mean_diff"])
            cells.append(ci(b))
        rows.append(f"{lab.split('$')[0]} & " + " & ".join(cells) + " \\\\")
    rows.append("\\midrule\nMean of the nine sets & " + " & ".join(pm(float(np.mean(means[p])), 5) for p, _ in pairs)
                + " \\\\")
    pre = r["preregistered"]
    return ("\\begin{table}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{2pt}\n"
            "\\resizebox{\\columnwidth}{!}{%\n\\begin{tabular}{l cccc}\n\\toprule\n"
            "Set & " + " & ".join(n for _, n in pairs) + " \\\\\n\\midrule\n" + "\n".join(rows) +
            "\n\\bottomrule\n\\end{tabular}}\n"
            "\\caption{\\textbf{Motion-adaptive keyframes $-$ uniform-$K$ at the same budget}, APD (T17,"
            " pre-registered; configuration selected on PointOdyssey validation clips"
            "). Paired-bootstrap 95\\% CI over sequences. Sliding-hard (2\\,cm) gains $\\geq$0.01 on"
            f" {pre['UQ']['P-T17b']['n_ge_0.01']}/{pre['UQ']['P-T17b']['n_sets']} sets (UQ) and"
            f" {pre['OD']['P-T17b']['n_ge_0.01']}/{pre['OD']['P-T17b']['n_sets']} (OD).}}\n"
            "\\label{tab:supp_t17}\n\\end{table}\n")


def t15_table() -> str:
    """T15 (pre-registered diagnostic): Point4D chunk-and-chain under per-chunk oracles, and uniform-48."""
    r = json.loads((R / "T15_stats_b" / "t15.json").read_text())
    sets = [("po_test1000", "PO-1000"), ("po_test2000", "PO-2000"), ("drlate600", "DR-late-600"), ("adt300", "ADT-300")]
    rows = []
    for s, lab in sets:
        d = r[s]
        c, q, u = d["chunk"], d["requery"], d["uniform48"]
        cells = [f"{c['base']['APD']:.3f}", f"{c['scale']['APD']:.3f}", f"{c['sim3']['APD']:.3f}",
                 f"{q['sim3']['APD']:.3f} ({d['chunk_ref']['sim3']['APD']:.3f})", f"{u['base']['APD']:.3f}",
                 f"{u['sim3']['APD']:.3f}"]
        rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    return ("\\begin{table}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{2pt}\n"
            "\\resizebox{\\columnwidth}{!}{%\n\\begin{tabular}{l ccc c cc}\n\\toprule\n"
            " & \\multicolumn{4}{c}{Point4D chunk-and-chain} & \\multicolumn{2}{c}{uniform-48} \\\\\n"
            "Set & as run & (a) scale & (b) Sim(3) & (c) re-query & as run & (b) Sim(3) \\\\\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n"
            "\\caption{\\textbf{Point4D's chunk-and-chain against uniform-48} (T15, pre-registered"
            " diagnostic; ground truth used as oracle). APD. Each oracle keeps the"
            " ones before it: (a) per-chunk median-norm scale, (b) per-chunk least-squares Sim(3) to the ground truth,"
            " (c) queries re-initialised from the ground truth at every chunk hand-over (in parentheses: (b) of the"
            " plain chunk-and-chain re-run in the same job). Last column: the same per-segment Sim(3) applied to"
            " uniform-48, which has no chunks.}\n"
            "\\label{tab:supp_t15}\n\\end{table}\n")


def t11_table() -> str:
    """T11 (pre-registered reference rows): SpatialTrackerV2. (a) step-1 check on WorldTrack-64 before and after the
    query-order fix (amendment A2), against the lowest published value (gate.json); (b) the test sets."""
    g1 = json.loads((R / "T11_step1" / "gate.json").read_text())["subsets"]
    g2 = json.loads((R / "T11_step1_a2" / "gate.json").read_text())["subsets"]
    wt = [("pstudio_mini", "PStudio"), ("po_mini", "PO"), ("ds_mini", "DR"), ("adt_mini", "ADT")]
    g3p = R / "T22_gate" / "gate.json"
    g3 = json.loads(g3p.read_text())["subsets"] if g3p.exists() else None
    rows1 = [f"{lab} & {g1[k]['APD']:.1f} & {g2[k]['APD']:.1f} & " + (f"{g3[k]['APD']:.1f} & " if g3 else "") +
             f"{g1[k]['lowest_published']:.1f} \\\\" for k, lab in wt]
    r = json.loads((R / "T11_stats" / "t11.json").read_text())
    r22 = json.loads((R / "T22_stats_b" / "t11.json").read_text())
    rows2 = []
    for s, lab in SETS_MAIN:
        cells = []
        for d in (r[s], r22[s]):
            n = f"{d['n_pred']}/{d['n_pred'] + d['n_oom']}"
            if not d["n_pred"]:
                cells.append(f"{n} & \\multicolumn{{2}}{{c}}{{out of memory}}")
                continue
            sm = d["summary"]
            cells.append(f"{n} & {sm['SpaTrackerV2']['APD']:.3f} & {sm['UQ uniform-64']['APD']:.3f}")
        d = r22[s]
        tail = (f"{d['summary']['OD uniform-32']['APD']:.3f} & {ci(d['pairs']['SpaTrackerV2 - UQ uniform-64']['APD'])} & "
                f"{d['summary']['SpaTrackerV2']['sec']:.0f}") if d["n_pred"] else "-- & -- & --"
        rows2.append(f"{lab.split('$')[0]} & " + " & ".join(cells) + f" & {tail} \\\\")
    return ("\\begin{table*}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
            "\\begin{tabular}{l cccc}\n\\toprule\n"
            "\\multicolumn{5}{l}{(a) WorldTrack-64, APD (\\%)} \\\\\n"
            "& \\multicolumn{2}{c}{T11, window 500} & T22 & lowest \\\\\n"
            "Subset & first run & order fixed & window 200 & published \\\\\n\\midrule\n" + "\n".join(rows1) +
            "\n\\bottomrule\n\\end{tabular}\n\n\\vspace{0.6em}\n"
            "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{l ccc ccc cc c}\n\\toprule\n"
            "\\multicolumn{10}{l}{(b) Test sets, APD on the clips SpatialTrackerV2 completed} \\\\\n"
            "& \\multicolumn{3}{c}{T11, window 500} & \\multicolumn{6}{c}{T22, window 200} \\\\\n"
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-10}\n"
            "Set & done & SpaTrkV2 & UQ uni-64 & done & SpaTrkV2 & UQ uni-64 & OD uni-32 & SpaTrkV2 $-$ UQ & s/clip \\\\\n"
            "\\midrule\n" + "\n".join(rows2) +
            "\n\\bottomrule\n\\end{tabular}}\n"
            "\\caption{\\textbf{SpatialTrackerV2 as a reference} (T11 and T22, pre-registered"
            "). Offline checkpoint, our frame-0 queries, same 95.6\\,GiB memory cap as the query models; T11: the"
            " released long-video configuration (tracker window 500 frames), T22: the checkpoint's own window of 200"
            " frames, chosen on validation data over the online model. (a) The pre-registered check flagged T11's first"
            " run; cause and fix in the text. Lowest published value: UniQuery4R Tab.~4. (b) done: clips completed /"
            " clips with frame-0 queries, the rest out of memory. UQ uni-64 and OD uni-32 on the same clips. Paired"
            " bootstrap 95\\% CI on the completed clips; s/clip: one 180\\,GB data-centre GPU.}\n"
            "\\label{tab:supp_t11}\n\\end{table*}\n")


T20_D = [("UQ", "whole", "UQ uniform-64", "whole clip"), ("UQ", "windows", "UQ uniform-64", "memory windows"),
         ("OD", "windows", "OD uniform-32", "memory windows"), ("4RC", "whole", "4RC uniform-128", "whole clip"),
         ("4RC", "windows", "4RC uniform-128", "memory windows")]


def t20_table() -> str:
    """T20 (pre-registered, post hoc on the test data): dense predictions sampled at the uniform-K frames and
    interpolated (sub) or moving-averaged (lp), against uniform-K; APD differences and survival."""
    r = json.loads((R / "T20_score_b" / "t20.json").read_text())
    S, pre = r["sets"], r["preregistered"]
    rows = []
    for m, d, u, dl in T20_D:
        for v, vl in (("sub", "sampled + interp."), ("lp", "moving average")):
            cells = [t13_cell(S[k]["bootstrap"].get(f"{m} uniform - {m} {d} {v} / APD")) for k, _ in T13_SETS]
            rows.append(f"{u} $-$ {dl}, {vl} & " + " & ".join(cells) + " \\\\")
    rows2 = []
    for m, d, u, dl in [x for x in T20_D if x[1] == "windows"]:
        for lab, ll in ((f"{m} uniform", u), (f"{m} {d}", f"{m} {dl}"), (f"{m} {d} sub", f"{m} {dl}, sampled + interp."),
                        (f"{m} {d} lp", f"{m} {dl}, moving average")):
            cells = [f"{S[k]['summary'][lab]['Survival']:.3f}" if lab in S[k]["summary"] else "--" for k, _ in T13_SETS]
            rows2.append(f"{ll} & " + " & ".join(cells) + " \\\\")
        rows2.append("\\midrule")
    a = pre["P-T20a"]
    head = "& " + " & ".join(n for _, n in T13_SETS) + " \\\\\n\\midrule\n"
    return ("\\begin{table*}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
            "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{l" + "c" * len(T13_SETS) + "}\n\\toprule\n"
            "(a) APD difference " + head + "\n".join(rows) + "\n\\midrule\n(b) Survival " + head +
            "\n".join(rows2[:-1]) + "\n\\bottomrule\n\\end{tabular}}\n"
            "\\caption{\\textbf{Uniform-$K$ and temporal smoothing} (T20, pre-registered before it was run;"
            " post hoc with respect to the test data). Each dense prediction is"
            " sampled at the frames uniform-$K$ of the same model encodes and linearly interpolated, or filtered by a"
            " centred moving average as wide as their spacing. (a) Mean per-sequence APD difference, paired bootstrap"
            " (10k resamples); bold: 95\\% interval excludes 0; --: strategy not run (out of memory). (b) Survival."
            f" Sampling closes at least half of a survival gap $\\geq$ 0.02 in {a['n_closes_half']} of {a['n_cases']}"
            " cases.}\n\\label{tab:supp_t20}\n\\end{table*}\n")


def t21_table() -> str:
    """T21 (pre-registered, post hoc on the test data): uniform-K tracks with the memory-window cameras of the same
    model, scored in each frame's camera as T14."""
    r = json.loads((R / "T21_score_b" / "t21.json").read_text())["sets"]
    sets = [("adt300", "ADT-300"), ("adtlong1000", "ADT-long-1000"), ("po_test1000", "PO-1000"),
            ("drlate600", "DR-late-600")]
    rows = []
    for k, lab in sets:
        first = True
        for m in ("UQ", "OD"):
            sm = r[k]["summary"]
            v = lambda key: " / ".join(f"{sm[f'{m} {x}'][key]:.3f}" for x in ("uniform", "windows", "hybrid"))  # noqa: E731
            pw, pu = r[k]["pairs"][f"{m} hybrid - {m} windows"], r[k]["pairs"][f"{m} hybrid - {m} uniform"]
            rows.append(f"{lab if first else ''} & {m} & {v('delta2d_avg')} & {v('apd3d_cam')} & "
                        f"{ci(pw['delta2d_avg'])} & {ci(pu['delta2d_avg'])} & {ci(pu['apd3d_cam'])} & "
                        f"{sm[f'{m} uniform']['rot_err_deg']:.1f} / {sm[f'{m} windows']['rot_err_deg']:.1f} \\\\")
            first = False
        rows.append("\\midrule")
    return ("\\begin{table*}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
            "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{l l cc ccc c}\n\\toprule\n"
            " & & \\multicolumn{2}{c}{uniform / windows / hybrid} & hybrid $-$ windows & \\multicolumn{2}{c}{hybrid"
            " $-$ uniform} & rotation error ($^\\circ$) \\\\\n"
            "Set & Model & 2D $<\\delta_\\mathrm{avg}$ & 3D APD & 2D & 2D & 3D APD & uniform / windows \\\\\n\\midrule\n"
            + "\n".join(rows[:-1]) + "\n\\bottomrule\n\\end{tabular}}\n"
            "\\caption{\\textbf{Uniform-$K$ tracks with per-frame cameras of memory windows} (T21, pre-registered before"
            " it was run; post hoc with respect to the test data). Hybrid: the"
            " uniform-$K$ tracks (UQ $K{=}64$, OD $K{=}32$) mapped into each frame's camera with the camera that the"
            " same model's memory windows predict, after one scale between the two runs fitted on the predictions only;"
            " scored as \\cref{tab:supp_t14}. Paired bootstrap 95\\% CI (10k resamples).}\n"
            "\\label{tab:supp_t21}\n\\end{table*}\n")


def _row(lab, cells):
    return f"{lab} & " + " & ".join(cells) + " \\\\"


def t23_table() -> str:
    """T23 (pre-registered, post hoc on the test data): OpenD4RT with two interleaved 32-frame grids."""
    r = json.loads((R / "T23_score" / "t23.json").read_text())
    W, C = r["world"], r["camera"]
    M = r["M"]["OD"]
    f = lambda v, d=3: "--" if v is None else f"{v:.{d}f}"   # noqa: E731
    sm = lambda k, lab, key: W[k]["summary"].get(lab, {}).get(key)   # noqa: E731
    bt = lambda k, p: t13_cell(W[k]["bootstrap"].get(p))   # noqa: E731
    U, X, Wn = "OD uniform", "OD multi", "OD windows"
    rows = [_row("APD uniform-32", [f(sm(k, U, "all")) for k, _ in T13_SETS]),
            _row(f"APD interleaved {M}$\\times$32", [f(sm(k, X, "all")) for k, _ in T13_SETS]),
            _row("APD memory windows", [f(sm(k, Wn, "all")) for k, _ in T13_SETS]),
            "\\midrule",
            _row("interleaved $-$ uniform, APD", [bt(k, f"{X} - {U} / all") for k, _ in T13_SETS]),
            _row("interleaved $-$ windows, APD", [bt(k, f"{X} - {Wn} / all") for k, _ in T13_SETS]),
            _row("interleaved $-$ uniform, hard-track APD", [bt(k, f"{X} - {U} / hardK32") for k, _ in T13_SETS]),
            _row("interleaved $-$ uniform, BI", [bt(k, f"{X} - {U} / BI_K32") for k, _ in T13_SETS]),
            _row("interleaved $-$ windows, BI", [bt(k, f"{X} - {Wn} / BI_K32") for k, _ in T13_SETS]),
            _row("survival uniform / interleaved", [f"{W[k]['survival']['summary'][U]:.2f} / "
                                                    f"{W[k]['survival']['summary'][X]:.2f}" for k, _ in T13_SETS]),
            _row("s per clip uniform / interleaved / windows",
                 [" / ".join(f(W[k]["timing"][lab], 1) for lab in (U, X)) + f" / {W[k]['timing'][Wn]:.0f}"
                  for k, _ in T13_SETS]),
            "\\midrule",
            _row("each frame's camera, 2D $\\delta_\\mathrm{avg}$ uni. / interl. / win.",
                 [" / ".join(f(C[k]["summary"][lab]["delta2d_avg"], 2) for lab in (U, X, Wn)) if k in C else "--"
                  for k, _ in T13_SETS]),
            _row("rotation error ($^\\circ$) uni. / interl. / win.",
                 [" / ".join(f(C[k]["summary"][lab]["rot_err_deg"], 1) for lab in (U, X, Wn)) if k in C else "--"
                  for k, _ in T13_SETS])]
    head = "& " + " & ".join(n for _, n in T13_SETS) + " \\\\\n\\midrule\n"
    return ("\\begin{table*}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
            "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{l" + "c" * len(T13_SETS) + "}\n\\toprule\n"
            "OpenD4RT " + head + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n"
            "\\caption{\\textbf{Interleaved uniform grids} (T23, pre-registered before it was run; post hoc with respect"
            f" to the test data). {M} grids of 32 frames, each holding frame 0 and"
            " frames spread over the whole video, offset from each other; one encoding per grid, merged after one scale"
            " per grid fitted on the frame-0 predictions. The number of grids was chosen on validation data (1 for"
            " UniQuery4R, which therefore has no test run). Differences: mean per sequence, paired bootstrap (10k"
            " resamples); bold: 95\\% interval excludes 0; --: not evaluable. Hard tracks and BI as \\cref{tab:hard};"
            " time on a 24\\,GB GPU. Last two rows: the four sets of \\cref{tab:supp_t14}.}\n"
            "\\label{tab:supp_t23}\n\\end{table*}\n")


def t24_table() -> str:
    """T24 (pre-registered, post hoc on the test data): uniform-K + lambda x the memory windows' high-frequency
    residual."""
    r = json.loads((R / "T24_score" / "t24.json").read_text())
    S, lam = r["sets"], r["lambda"]
    name = {"UQ": ("UniQuery4R", 64), "OD": ("OpenD4RT", 32), "4RC": ("4RC", 128)}
    rows = []
    for m, l_ in lam.items():
        F, U, Wn = f"{m} fused{l_}", f"{m} uniform", f"{m} windows"
        bt = lambda k, p: t13_cell(S[k]["bootstrap"].get(p))   # noqa: E731
        n, K = name[m]
        rows += [f"\\multicolumn{{{len(T13_SETS) + 1}}}{{l}}{{\\emph{{{n}, uniform-{K} + {l_:g} $\\times$ windows"
                 " residual}} \\\\",
                 _row("fused $-$ uniform, APD", [bt(k, f"{F} - {U} / all") for k, _ in T13_SETS]),
                 _row("fused $-$ windows, APD", [bt(k, f"{F} - {Wn} / all") for k, _ in T13_SETS]),
                 _row("fused $-$ uniform, hard-track APD", [bt(k, f"{F} - {U} / hardK32") for k, _ in T13_SETS]),
                 _row("fused $-$ uniform, BI", [bt(k, f"{F} - {U} / BI_K32") for k, _ in T13_SETS]),
                 _row("survival uniform / fused", [f"{S[k]['summary'][U]['Survival']:.2f} / "
                                                   f"{S[k]['summary'][F]['Survival']:.2f}" for k, _ in T13_SETS]),
                 "\\midrule"]
    head = "& " + " & ".join(n for _, n in T13_SETS) + " \\\\\n\\midrule\n"
    return ("\\begin{table*}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
            "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{l" + "c" * len(T13_SETS) + "}\n\\toprule\n"
            + head + "\n".join(rows[:-1]) + "\n\\bottomrule\n\\end{tabular}}\n"
            "\\caption{\\textbf{Coverage plus density} (T24, pre-registered before it was run; post hoc with respect to"
            " the test data). Fused: uniform-$K$ tracks plus $\\lambda$ times the"
            " memory windows' motion between uniform-$K$'s frames (the windows' tracks minus their own interpolation"
            " from those frames, after one scale fitted on the predictions). $\\lambda$ was chosen on validation data;"
            " for 4RC no $\\lambda$ raised hard-track APD on validation, so it has no test run. The fused prediction"
            " needs both runs. Differences as \\cref{tab:supp_t23}.}\n"
            "\\label{tab:supp_t24}\n\\end{table*}\n")


# ---- R5: HOT3D-Long (T25), density on demand (T26), frame law (T27), rebuild check (M03) ------------------------
T25_ROWS = [("UQ", "Uniform-64 + interp.", "UQ uniform"), ("UQ", "Memory windows", "UQ windows"), ("UQ", "Whole clip", "UQ whole"),
            ("OD", "Uniform-32 + interp.", "OD uniform"), ("OD", "Memory windows", "OD windows"),
            ("OD", "Anchor clip (official)", "OD anchor"),
            ("4RC", "Uniform-128 + interp.", "4RC uniform"), ("4RC", "Memory windows", "4RC windows"),
            ("P4D", "Uniform-48 + interp.", "P4D uniform48"), ("P4D", "Chunk-and-chain (official)", "P4D official")]
T25_METRICS = [("all", "all"), ("strong", "strong"), ("burst", "burst"), ("BI_K32", "BI")]
T25_SETS = [("hot3d500", "HOT3D-500"), ("hot3d1000", "HOT3D-1000")]
T25_FINE = [("all@0.05", "all, 5\\,cm$^\\ddagger$"), ("strong@0.05", "strong, 5\\,cm$^\\ddagger$")]
T25_PAIRS = [("UQ windows", "UQ uniform", "UQ windows $-$ uniform-64"), ("UQ whole", "UQ uniform", "UQ whole clip $-$ uniform-64"),
             ("OD windows", "OD uniform", "OD windows $-$ uniform-32"), ("OD anchor", "OD uniform", "OD anchor clip $-$ uniform-32"),
             ("4RC windows", "4RC uniform", "4RC windows $-$ uniform-128"),
             ("P4D official", "P4D uniform48", "P4D chunk-and-chain $-$ uniform-48$^\\dagger$")]


def _boot(per_seq, a, b, k):
    """The T25 bootstrap (ff3d.eval.hard_tracks.bootstrap: 10k, seed 0) on logged per-sequence values."""
    from ff3d.eval.hard_tracks import bootstrap
    if a not in per_seq or b not in per_seq:
        return None
    A, B = per_seq[a], per_seq[b]
    d = [A[c][k] - B[c][k] for c in A if c in B and A[c].get(k) is not None and B[c].get(k) is not None]
    return bootstrap(d) if d else None


def _ci_cell(b):
    if not b or b.get("mean_diff") is None:
        return "--"
    s = lambda x: f"{x:+.3f}".replace("0.", ".", 1).replace("+", "$+$").replace("-", "$-$")   # noqa: E731
    v = f"{s(b['mean_diff'])} [{s(b['ci95'][0])}, {s(b['ci95'][1])}]"
    return f"\\textbf{{{v}}}" if b["ci95"][0] > 0 or b["ci95"][1] < 0 else v


def t25_main_table() -> str:
    r = json.loads((R / "T25_final" / "t25.json").read_text())
    rows, last = [], None
    for model, lab, key in T25_ROWS:
        if last and model != last:
            rows.append("\\midrule")
        last = model
        cells = []
        for s, _ in T25_SETS:
            S = r[s]["summary"]
            for k, _ in T25_METRICS:
                if key not in S:
                    cells.append("--")
                    continue
                best = max(S[o][k] for m, _, o in T25_ROWS if m == model and o in S)
                v = f"{S[key][k]:.3f}".lstrip("0")
                cells.append(f"\\textbf{{{v}}}" if S[key][k] == best else v)
        rows.append(f"{model} & {DISP.get(lab, lab)} & " + " & ".join(cells) + " \\\\")
    head = " & ".join(n for _, n in T25_METRICS)
    return ("\\begin{table}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{2.5pt}\n"
            "\\resizebox{\\linewidth}{!}{%\n\\begin{tabular}{ll cccc cccc}\n\\toprule\n"
            " & & \\multicolumn{4}{c}{HOT3D-500 (120 clips)} & \\multicolumn{4}{c}{HOT3D-1000 (32 clips)} \\\\\n"
            f"Model & Inference strategy & {head} & {head} \\\\\n\\midrule\n" + "\n".join(rows) +
            "\n\\bottomrule\n\\end{tabular}}\n"
            "\\caption{\\textbf{HOT3D-Long} (pre-registered, amended before any model run). APD"
            " over all point-frames, on tracks moving $\\geq$10\\,cm (strong), on point-frames that 32-frame"
            " interpolation misses by $\\geq$5\\,cm (burst), and BI. Bold: best of the model."
            " Paired differences: \\cref{tab:supp_t25}.}\n\\label{tab:hot3d}\n\\end{table}\n")


def t25_supp_table() -> str:
    r = json.loads((R / "T25_final" / "t25.json").read_text())
    rows = []
    for s, name in T25_SETS:
        rows.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{{name}}}}} \\\\")
        for a, b, lab in T25_PAIRS:
            if a not in r[s]["per_sequence"]:
                continue
            rows.append(f"{lab} & " + " & ".join(_ci_cell(_boot(r[s]["per_sequence"], a, b, k)) for k, _ in T25_METRICS + T25_FINE) + " \\\\")
        rows.append("\\midrule")
    head = " & ".join(n for _, n in T25_METRICS + T25_FINE)
    return ("\\begin{table*}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
            "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{l cccccc}\n\\toprule\n"
            f"Pair & {head} \\\\\n\\midrule\n" + "\n".join(rows[:-1]) +
            "\n\\bottomrule\n\\end{tabular}}\n"
            "\\caption{\\textbf{Paired differences on HOT3D-Long}: mean,"
            " 95\\% paired bootstrap interval over clips (10k resamples); bold: excludes zero. Subsets count a clip when"
            " it has the required tracks or point-frames. $^\\dagger$Not among the pairs named in advance; computed post hoc"
            " from the logged per-clip values. $^\\ddagger$APD at the single threshold 0.05\\,m, post hoc. UniQuery4R's whole clip"
            " was planned on HOT3D-500 only.}\n"
            "\\label{tab:supp_t25}\n\\end{table*}\n")


def hot3d_clips_table() -> str:
    """HOT3D-Long clip list from the logged build gates (results/runs/data/hot3d_build{500,1000}/gate.json)."""
    D = R.parent / "data"
    c500 = sorted(json.loads((D / "hot3d_build500" / "gate.json").read_text())["per_clip"])
    c1000 = set(json.loads((D / "hot3d_build1000" / "gate.json").read_text())["per_clip"])
    assert c1000 <= set(c500)
    cells = [n.replace("_", "\\_") + ("$^\\ast$" if n in c1000 else "") for n in c500]
    ncol = 4
    rows = -(-len(cells) // ncol)
    lines = [" & ".join(cells[i + j * rows] if i + j * rows < len(cells) else "" for j in range(ncol)) + " \\\\"
             for i in range(rows)]
    return ("\\begin{table*}[t]\n\\centering\n\\scriptsize\n\\setlength{\\tabcolsep}{6pt}\n"
            "\\begin{tabular}{" + "l" * ncol + "}\n\\toprule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
            f"\\caption{{\\textbf{{HOT3D-Long clips}}. Name: HOT3D sequence and the first"
            f" HOT3D-Clips training clip (Aria) of a run of contiguous clips; HOT3D-500 uses its first 500 frames"
            f" ({len(c500)} clips), HOT3D-1000 its first 1000 ($^\\ast$, {len(c1000)} clips).}}\n"
            "\\label{tab:supp_hot3d_clips}\n\\end{table*}\n")


def t28_table() -> str:
    r = json.loads((R / "T28_score_b" / "t28.json").read_text())
    pairs = [("OD", "OD anchor clip $-$ uniform-32"), ("P4D", "P4D chunk-and-chain $-$ uniform-48"),
             ("UQ win", "UQ windows $-$ uniform-64$^\\ast$"), ("OD win", "OD windows $-$ uniform-32$^\\ast$")]
    cols = [("adv_near", "near"), ("adv_far", "far"), ("far_minus_near", "far $-$ near"), ("adv", "all burst"),
            ("resample_loss", "loss by resampling"), ("resampled_minus_uniform", "resampled $-$ uniform")]
    rows = []
    for s_, name in T25_SETS:
        rows.append(f"\\multicolumn{{{len(cols) + 1}}}{{l}}{{\\emph{{{name}}}}} \\\\")
        for k, lab in pairs:
            rows.append(f"{lab} & " + " & ".join(_ci_cell(r[s_]["summary"][k][c]) for c, _ in cols) + " \\\\")
        rows.append("\\midrule")
    return ("\\begin{table*}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
            "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{l" + "c" * len(cols) + "}\n\\toprule\n"
            "Pair & " + " & ".join(n for _, n in cols) + " \\\\\n\\midrule\n" + "\n".join(rows[:-1]) +
            "\n\\bottomrule\n\\end{tabular}}\n"
            "\\caption{\\textbf{Burst point-frames by distance to uniform-$K$'s frames} (T28; both predictions not"
            " confirmed). Burst APD differences, mean and 95\\% paired bootstrap"
            " interval over clips; bold: excludes zero. Near: within a quarter of uniform-$K$'s frame spacing; far: beyond."
            " Resampled: the first strategy's prediction kept at uniform-$K$'s frames and linearly interpolated."
            " $^\\ast$Descriptive, not among the predictions.}\n\\label{tab:supp_t28}\n\\end{table*}\n")


def t26_table() -> str:
    r = json.loads((R / "T26_full" / "t26.json").read_text())
    names = dict(T13_SETS) | {"hot3d500": "HOT3D-500", "hot3d1000": "HOT3D-1000"}
    gated = {m: f"{m} gated" + "_".join(str(x) for x in v) for m, v in r["selected"].items()}
    f = lambda x: "--" if x is None else f"{x:.3f}".lstrip("0")   # noqa: E731
    rows = []
    for s, v in r["sets"].items():
        S = v["summary"]
        cells = []
        for m in ("UQ", "OD"):
            t = (f"{m} uniform", f"{m} windows", gated[m])
            for k in ("all", "burst", "BI_K32"):
                cells.append(" / ".join(f(S[x].get(k)) for x in t))
            cells.append(f"{S[gated[m]]['share']:.2f}")
        rows.append(f"{names[s]} & " + " & ".join(cells) + " \\\\")
    return ("\\begin{table*}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
            "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{l cccc cccc}\n\\toprule\n"
            " & \\multicolumn{4}{c}{UniQuery4R} & \\multicolumn{4}{c}{OpenD4RT} \\\\\n"
            "Set & all & burst & BI & blocks & all & burst & BI & blocks \\\\\n\\midrule\n" + "\n".join(rows) +
            "\n\\bottomrule\n\\end{tabular}}\n"
            "\\caption{\\textbf{Density on demand} (T26; negative result). APD on all"
            " point-frames, APD on burst point-frames and BI, as uniform-$K$ / memory windows / gated; blocks: share of"
            " the memory-window blocks the gate runs. ADT-long rows use the rebuilt clips (\\cref{tab:supp_m03}). The"
            " burst columns also give the burst metric on the sets other than HOT3D-Long (post hoc).}\n"
            "\\label{tab:supp_t26}\n\\end{table*}\n")


def t27_table() -> str:
    r = json.loads((R / "T27_score" / "t27.json").read_text())["summary"]
    names = dict(T13_SETS) | {"hot3d500": "HOT3D-500", "hot3d1000": "HOT3D-1000"}
    Ks = ["8", "16", "32", "64", "128", "256"]
    rows = []
    for s, v in r["sets"].items():
        cells = [f"{v['apd'][k]:.3f}".lstrip("0") for k in Ks]
        rows.append(f"{names.get(s, s)} & {v['n']} & " + " & ".join(cells) +
                    f" & {v['K_int_mean']:.0f} & {v['K_sat_mean']:.0f} & {v['rho']:.2f}"
                    f" & {v['auto']['mean_K']:.0f} / {v['auto']['apd']:.3f} \\\\")
    return ("\\begin{table*}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n"
            "\\begin{tabular}{lc cccccc ccc c}\n\\toprule\n"
            "Set & $n$ & " + " & ".join(f"$K{{=}}{k}$" for k in Ks) +
            " & $K_\\mathrm{int}$ & $K_\\mathrm{sat}$ & $\\rho$ & Auto-$K$ (mean $K$ / APD) \\\\\n\\midrule\n" +
            "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
            "\\caption{\\textbf{UniQuery4R's APD by number of encoded frames} (T27; both predictions not confirmed"
            "). $K_\\mathrm{int}$: smallest $K$ at which ground-truth interpolation"
            " reaches 0.95 APD on dynamic points, $K_\\mathrm{sat}$: smallest $K$ within 0.005 of APD at $K{=}256$ (means"
            " over clips), $\\rho$: their Spearman correlation over clips. ADT-long-1000 uses the rebuilt clips (\\cref{tab:supp_m03}).}\n\\label{tab:supp_t27}\n\\end{table*}\n")


def m03_table() -> str:
    t26 = json.loads((R / "T26_full" / "t26.json").read_text())["sets"]
    logged = {"UQ": ("T08_uq/uq_uniform64", "T08_uq/uq_memwin"), "OD": ("T08_od/od_uniform32", "T08_od/od_memwin")}
    stats = {"UQ": "uq_uniform64_vs_memwin.json", "OD": "od_uniform32_vs_memwin.json"}
    rows = []
    for m, (ru, rw) in logged.items():
        st = json.loads((R / "T08_stats" / stats[m]).read_text())["sets"]
        for s, n in (("adtlong1000", "ADT-long-1000"), ("adtlong2000", "ADT-long-2000")):
            S, P = t26[s]["summary"], t26[s]["per_sequence"]
            lu = json.loads((R / ru / f"metrics_{s}.json").read_text())["summary"]["APD"]
            lw = json.loads((R / rw / f"metrics_{s}.json").read_text())["summary"]["APD"]
            b = _boot(P, f"{m} uniform", f"{m} windows", "all")
            rows.append(f"{m} & {n} & {lu:.3f} $\\to$ {S[f'{m} uniform']['all']:.3f} & "
                        f"{lw:.3f} $\\to$ {S[f'{m} windows']['all']:.3f} & "
                        f"{_ci_cell(st[s]['APD'])} & {_ci_cell(b)} \\\\")
    return ("\\begin{table*}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
            "\\begin{tabular}{ll cc cc}\n\\toprule\n"
            "Model & Set & uniform-$K$, logged $\\to$ rebuilt & windows, logged $\\to$ rebuilt & uniform $-$ windows, logged"
            " & uniform $-$ windows, rebuilt \\\\\n\\midrule\n" + "\n".join(rows) +
            "\n\\bottomrule\n\\end{tabular}\n"
            "\\caption{\\textbf{ADT-long, two query samples}. The rebuilt clips hold the same"
            " frames; slightly different person masks change the candidate pixels and hence which 1024 tracks are drawn."
            " \\Cref{tab:main,tab:confirm_adt} report the logged sample. Differences: mean, 95\\% paired bootstrap"
            " interval; bold: excludes zero.}\n\\label{tab:supp_m03}\n\\end{table*}\n")


def main_v2_entry(out: Path):
    if (R / "T25_final" / "t25.json").exists():
        (out / "v2_hot3d.tex").write_text(t25_main_table())
        (out / "supp_t25.tex").write_text(t25_supp_table())
    if (R.parent / "data" / "hot3d_build500" / "gate.json").exists():
        (out / "supp_hot3d_clips.tex").write_text(hot3d_clips_table())
    if (R / "T26_full" / "t26.json").exists():
        (out / "supp_t26.tex").write_text(t26_table())
        (out / "supp_m03.tex").write_text(m03_table())
    if (R / "T28_score_b" / "t28.json").exists():
        (out / "supp_t28.tex").write_text(t28_table())
    if (R / "T29_score" / "t29.json").exists():
        (out / "supp_t29.tex").write_text(t29_table())
    if (R / "T30_stats" / "t30.json").exists():
        for n_, f_ in (("a", t30a_table), ("b", t30b_table), ("c", t30c_table), ("d", t30d_table)):
            (out / f"supp_t30{n_}.tex").write_text(f_())
        (out / "supp_summary.tex").write_text(summary_table())
    if (R / "T27_score" / "t27.json").exists():
        (out / "supp_t27.tex").write_text(t27_table())
    (out / "v2_main.tex").write_text(main_v2())
    if (R / "T10_stats").exists():
        (out / "supp_4rc.tex").write_text(t10_4rc_table())
    if (R / "T18_stats" / "t18.json").exists():
        (out / "supp_t18.tex").write_text(t18_table())
    if (R / "T14_score" / "t14.json").exists():
        (out / "supp_t14.tex").write_text(t14_table())
    if (R / "T11_stats" / "t11.json").exists() and (R / "T22_stats_b" / "t11.json").exists():
        (out / "supp_t11.tex").write_text(t11_table())
    if (R / "T15_stats_b" / "t15.json").exists():
        (out / "supp_t15.tex").write_text(t15_table())
    if (R / "T17_score" / "t17.json").exists():
        (out / "supp_t17.tex").write_text(t17_table())
    if (R / "T20_score_b" / "t20.json").exists():
        (out / "supp_t20.tex").write_text(t20_table())
    if (R / "T21_score_b" / "t21.json").exists():
        (out / "supp_t21.tex").write_text(t21_table())
    if (R / "T23_score" / "t23.json").exists():
        (out / "supp_t23.tex").write_text(t23_table())
    if (R / "T24_score" / "t24.json").exists():
        (out / "supp_t24.tex").write_text(t24_table())
    if (R / "T32_stats" / "pairs").exists():
        (out / "supp_t32.tex").write_text(t32_table())
    if (R / "T31_uq" / "spread" / "metrics_val1000.json").exists():
        (out / "v2_mw_ablation.tex").write_text(t31_table())
    (out / "v2_interp.tex").write_text(oracle_v2())
    (out / "supp_fine.tex").write_text(fine_table())
    if (R / "T09_hard_tracks" / "hard_tracks.json").exists():
        (out / "v2_hard.tex").write_text(hard_table())
    if (R / "T08_stats" / "hard_tracks.json").exists():
        (out / "v2_confirm_adt.tex").write_text(confirm_adt_table())
        (out / "supp_adtlong.tex").write_text(supp_adtlong_table())
    if (R / "T07_A_difficulty" / "difficulty.json").exists():
        for name, tex in t07_tables().items():
            (out / name).write_text(tex)
    if (R / "T13_review" / "t13_po_test500.json").exists():
        (out / "supp_dyn.tex").write_text(t13_dyn_table())
        (out / "supp_hard_defs.tex").write_text(t13_hard_table())
        (out / "supp_pose.tex").write_text(t13_pose_table())



def t31_table() -> str:
    """T31 (pre-registered, validation only): memory-window components on PO-val-1000 / -500. Each variant is compared
    with the full method run in the same job on the same GPU type (UniQuery4R's memory rows: addendum B1, T31_uqmem).
    APD and the paired difference to the full method with a 95% bootstrap interval."""
    full, reg = f"{MW_NAME} (ours)", "\\quad without registration"
    rec, nom = "\\quad recent instead of spread memory", "\\quad without memory"
    spec = [("UQ", [("T31_uq", "spread", full), ("T31_uq", "noreg", reg), ("T31_uqmem", "recent", rec),
                    ("T31_uqmem", "nomem", nom)]),
            ("OD", [("T31_od", "spread", full), ("T31_od", "noreg", reg), ("T31_od", "recent", rec),
                    ("T31_od", "nomem", nom)]),
            ("4RC", [("T31_arc", "spread", full), ("T31_arc", "noreg", reg)])]
    rows, last = [], None
    for model, variants in spec:
        for run, v, lab in variants:
            if not (R / run / v / "metrics_val1000.json").exists():
                continue
            if last not in (None, model):
                rows.append("\\midrule")
            last = model
            cells = []
            for key in ("val1000", "val500"):
                m = summary(f"{run}/{v}", key)
                cells.append(f3(m["APD"]) if m else "--")
            d = "--"
            if v != "spread":
                pj = R / run / f"paired_{v}_vs_spread.json"
                b = json.loads(pj.read_text())["sets"]["val1000"]["APD"] if pj.exists() else None
                if b:
                    d = f"{b['mean_diff']:+.3f} [{b['ci95'][0]:+.3f}, {b['ci95'][1]:+.3f}]"
                    d = d.replace("+0.", "$+$.").replace("-0.", "$-$.")
            rows.append(f"{model} & {lab} & {cells[0]} & {d} & {cells[1]} \\\\")
    return ("\\begin{table}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
            "\\resizebox{\\columnwidth}{!}{%\n\\begin{tabular}{ll c c c}\n\\toprule\n"
            "Model & Variant & PO-val-1000 & $\\Delta$ [95\\% CI] & PO-val-500 \\\\\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n"
            "\\caption{\\textbf{MemWin components} (validation only, pre-registered). APD on PointOdyssey"
            " validation; $\\Delta$: paired difference to the full method on PO-val-1000, run in the same job. Without"
            " registration, each window keeps its own predicted scale; recent: the last 8 block-end frames instead of 8"
            " spread over the history. 4RC (10\\,min per clip) ran on PO-val-1000 only.}\n\\label{tab:mw_ablation}\n"
            "\\end{table}\n")


# References of T32 (as in scripts/repro/t31_t32.sh): Point4D's chunk-and-chain mode and uniform-48 per set
T32_CHUNK = {"po_test500": "T01_point4d", "po_test1000": "T01_point4d", "po_test2000": "T02_point4d",
             "dr_test300": "T01_point4d", "drlate600": "T04_uq/point4d", "adt300": "T01_point4d",
             "pstudio150": "T01_point4d", "adtlong1000": "T08_point4d/point4d", "adtlong2000": "T08_point4d/point4d",
             "hot3d500": "R5_p4d/official", "hot3d1000": "R5_p4d/official"}
T32_UNI48 = {k: "T12_point4d_uniform48" for k in ("po_test500", "po_test1000", "po_test2000", "dr_test300", "drlate600",
                                                  "adt300", "pstudio150")}
T32_UNI48.update({"hot3d500": "R5_p4d/uniform48", "hot3d1000": "R5_p4d/uniform48"})
T32_SETS = SETS_MAIN + [("hot3d500", "HOT3D-500"), ("hot3d1000", "HOT3D-1000")]


def t32_table() -> str:
    """T32 (pre-registered 56e4002, amendment A1): Point4D memory windows on every test set against its chunk-and-chain
    mode and uniform-48; paired bootstrap over sequences from T32_stats (APD, 95% CI; bold: interval excludes zero)."""
    rows = []
    for key, name in T32_SETS:
        a = summary(T32_RUNS[key], key)
        c = summary(T32_CHUNK[key], key)
        u = summary(T32_UNI48[key], key) if key in T32_UNI48 else None
        cells = [f3(c["APD"]) if c else "--", f3(a["APD"]) if a else "--"]
        for ref in ("CHUNK", "UNI48"):
            pj = R / "T32_stats" / "pairs" / f"{key}_vs_{ref}.json"
            b = json.loads(pj.read_text())["sets"][key]["APD"] if pj.exists() else None
            cells.append(_ci_cell(b))
        rows.append(f"{name} & {cells[0]} & {cells[1]} & {cells[2]} & {f3(u['APD']) if u else '--'} & {cells[3]} \\\\")
    return ("\\begin{table}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{2.5pt}\n"
            "\\resizebox{\\columnwidth}{!}{%\n\\begin{tabular}{l cc c c c}\n\\toprule\n"
            "Set & Chunk-and-chain & MemWin & $\\Delta$ [95\\% CI] & Uniform-48 & $\\Delta$ [95\\% CI] \\\\\n"
            "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n"
            "\\caption{\\textbf{MemWin for Point4D} (pre-registered, configuration fixed in advance by rule). APD;"
            " $\\Delta$: MemWin minus the strategy to its left, paired bootstrap over sequences (bold: interval"
            " excludes zero); --: not run. $^\\star$As in \\cref{tab:main}.}\n\\label{tab:supp_t32}\n\\end{table}\n")


def fine_table() -> str:
    fine = json.loads((R / "T06_fine" / "fine.json").read_text())
    labs = ["UQ whole", "UQ windows", "UQ uniform-64", "OD anchor clip", "OD windows", "OD uniform-32", "Point4D"]
    rows = []
    for key, name in SETS_V2:
        o = fine[key]["oracle"]["K32"]
        cells = [f"{o['dyn@std']:.3f} / {o['dyn@0.05']:.3f} / {o['dyn@0.02']:.3f}"]
        for lab in labs:
            v = fine[key].get(lab)
            cells.append(f"{v['dyn@std']:.2f} / {v['dyn@0.05']:.2f} / {v['dyn@0.02']:.2f}" if v else "--")
        rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
    head = " & ".join(["GT interp. $K{=}32$"] + labs)
    return ("\\begin{table*}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n\\resizebox{\\textwidth}{!}{%\n"
            "\\begin{tabular}{l cccccccc}\n\\toprule\n"
            f"Set & {head} \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n"
            "\\caption{\\textbf{Dynamic points at finer thresholds}. APD on dynamic points"
            " (ground-truth path $>$ 1\\,cm) at the standard thresholds / at 0.05\\,m / at 0.02\\,m, same global scale as the"
            " protocol. First column: ground-truth tracks kept at 32 evenly spaced frames and linearly interpolated (no"
            " model).}\n\\label{tab:supp_fine}\n\\end{table*}\n")



def t07_tables() -> dict:
    """Supplementary tables for the reviewer experiments (T07): difficulty bins, mid-video queries, seeds."""
    out = {}
    d = json.loads((R / "T07_A_difficulty" / "difficulty.json").read_text())
    rows = []
    for key, name in SETS_V2:
        for model in ("UQ", "OD"):
            v = d[key][model]
            cells = []
            for b, n in v["n_tracks"].items():
                u, w = v["APD"]["uniform"][b], v["APD"]["windows"][b]
                cells.append("--" if not n else f"{f3(u)} / {f3(w)} ({n})")
            rows.append(f"{name if model == 'UQ' else ''} & {model} & " + " & ".join(cells) + " \\\\")
    out["supp_difficulty.tex"] = (
        "\\begin{table*}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n"
        "\\begin{tabular}{ll cccc}\n\\toprule\n"
        "Set & Model & $<$1\\,cm & 1--5\\,cm & 5--20\\,cm & $\\geq$20\\,cm \\\\\n\\midrule\n" + "\n".join(rows) +
        "\n\\bottomrule\n\\end{tabular}\n\\caption{\\textbf{APD by interpolation difficulty}"
        ": uniform-$K$ / memory windows (number of tracks). A track's difficulty is the mean error of"
        " ground-truth linear interpolation from the $K$ frames of the model's uniform-$K$ strategy ($K{=}64$ UniQuery4R,"
        " $K{=}32$ OpenD4RT); point-frames are pooled per bin after each sequence's protocol scale.}\n"
        "\\label{tab:supp_difficulty}\n\\end{table*}\n")
    mid = {("UQ", st): (R / ("T07_B_mid_uq_whole_rerun2" if st == "whole" else f"T07_B_mid_uq/{st}")) for st in ("whole", "uniform", "memwin")}
    mid.update({("OD", st): R / f"T07_B_mid_od/{st}" for st in ("uniform", "memwin")})
    rows = []
    for (model, st), run in mid.items():
        cells = []
        for key in ("po_test1000", "drlate600", "adt300"):
            f = run / f"metrics_{key}.json"
            if not f.exists() and model == "UQ" and st == "whole":
                f = R / "T07_B_mid_uq" / "whole" / f"metrics_{key}.json"
            m = json.loads(f.read_text())["summary"] if f.exists() else None
            cells.append(f"{m['APD']:.3f} / {m['APD_dyn']:.3f}" if m else "--")
        lab = {"whole": "whole clip", "memwin": "memory windows",
               "uniform": "uniform-64" if model == "UQ" else "uniform-32"}[st]
        rows.append(f"{model} & {lab} & " + " & ".join(cells) + " \\\\")
    out["supp_midquery.tex"] = (
        "\\begin{table}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
        "\\begin{tabular}{ll ccc}\n\\toprule\nModel & Strategy & PO-1000 & DR-late-600 & ADT-300 \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\caption{\\textbf{Queries from the middle frame}, tracked"
        " forward and backward, evaluated in the query frame's camera: APD all / dynamic points"
        ".}\n\\label{tab:supp_midquery}\n\\end{table}\n")
    if (R / "T07_C_bootstrap" / "status.txt").exists():
        out["supp_seeds.tex"] = seeds_table()
    if (R / "T07_D_spline_v2" / "spline.json").exists():
        out["supp_spline.tex"] = spline_table()
    return out


def seed_run(S, model, st, key):  # same mapping as scripts/t07_seed_bootstrap.sh
    if S == 0:
        if key == "drlate600":
            return R / f"T04_{model}" / st
        return R / {"uq/whole": "T01_uq_whole", "uq/memwin": "T01_uq_memwin", "uq/uniform64": "T05_uq_uniform64",
                    "od/official": "T01_od_official", "od/memwin": "T01_od_memwin",
                    "od/uniform32": "T03_od_uniform32"}[f"{model}/{st}"]
    if S == 2 and (model, st, key) == ("uq", "whole", "po_test1000"):
        return R / "T07_C_seed2_whole_rerun"
    return R / f"T07_C_seeds_{model}" / f"seed{S}" / st


def seeds_table() -> str:
    sets = [("po_test1000", "PO-1000"), ("drlate600", "DR-late-600")]
    names = {"whole": "whole clip", "memwin": "memory windows", "uniform64": "uniform-64", "official": "anchor clip",
             "uniform32": "uniform-32"}
    rows = []
    for model, sts in (("uq", ("whole", "memwin", "uniform64")), ("od", ("official", "memwin", "uniform32"))):
        for st in sts:
            cells = []
            for key, _ in sets:
                for S in (0, 1, 2):
                    f = seed_run(S, model, st, key) / f"metrics_{key}.json"
                    cells.append(f3(json.loads(f.read_text())["summary"]["APD"]))
            rows.append(f"{model.upper()} {names[st]} & " + " & ".join(cells) + " \\\\")
    rows.append("\\midrule")
    for pair in ("uq:memwin:whole", "uq:uniform64:whole", "uq:uniform64:memwin", "od:memwin:official",
                 "od:uniform32:official", "od:uniform32:memwin"):
        model, a, b = pair.split(":")
        cells = []
        for key, _ in sets:
            for S in (0, 1, 2):
                r = json.loads((R / "T07_C_bootstrap" / f"seed{S}_{key}_{model}_{a}_vs_{b}.json").read_text())
                r = r["sets"][key]["APD"]
                sig = r["ci95"][0] > 0 or r["ci95"][1] < 0
                v = f"{r['mean_diff']:+.3f}"
                cells.append(f"\\textbf{{{v}}}" if sig else v)
        rows.append(f"{model.upper()} {names[a]} $-$ {names[b]} & " + " & ".join(cells) + " \\\\")
    head = " & ".join(f"\\multicolumn{{3}}{{c}}{{{n}}}" for _, n in sets)
    return ("\\begin{table}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{2.5pt}\n"
            "\\resizebox{\\linewidth}{!}{%\n\\begin{tabular}{l ccc ccc}\n\\toprule\n"
            f" & {head} \\\\\nQuery seed & 0 & 1 & 2 & 0 & 1 & 2 \\\\\n\\midrule\n" + "\n".join(rows) +
            "\n\\bottomrule\n\\end{tabular}}\n\\caption{\\textbf{Query-sampling seeds}."
            " Top: APD with three different sets of 1024 query tracks per clip (seed 0 is the set used everywhere else)."
            " Bottom: paired difference over sequences; bold: 95\\% bootstrap interval excludes zero.}\n"
            "\\label{tab:supp_seeds}\n\\end{table}\n")


def spline_table() -> str:
    sp = json.loads((R / "T07_D_spline_v2" / "spline.json").read_text())
    rows = []
    for key, name in SETS_V2:
        v = sp[key]
        cells = [f"{v[f'{lab}/linear'][m]:.3f} / {v[f'{lab}/cubic'][m]:.3f}"
                 for lab, m in (("UQ uniform-64", "all@std"), ("OD uniform-32", "all@std"), ("UQ uniform-64", "dyn@0.05"),
                                ("GT K32", "dyn@0.05"))]
        rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
    return ("\\begin{table}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{2.5pt}\n"
            "\\resizebox{\\linewidth}{!}{%\n\\begin{tabular}{l cccc}\n\\toprule\n"
            " & \\multicolumn{2}{c}{APD, all points} & \\multicolumn{2}{c}{dynamic points, 0.05\\,m} \\\\\n"
            "Set & UQ uniform-64 & OD uniform-32 & UQ uniform-64 & GT interp.\\ $K{=}32$ \\\\\n\\midrule\n" +
            "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n\\caption{\\textbf{Linear / cubic-spline interpolation}"
            " between the encoded frames. Last column: ground truth kept at 32"
            " frames, no model.}\n\\label{tab:supp_spline}\n\\end{table}\n")


# ---- T13 (review analyses; its pre-registration) ---------------------------------------------------
T13_SETS = [("po_test500", "PO-500"), ("po_test1000", "PO-1000"), ("po_test2000", "PO-2000"), ("dr_test300", "DR-300"),
            ("drlate600", "DR-late-600"), ("adt300", "ADT-300"), ("pstudio150", "PStudio"),
            ("adtlong1000", "ADT-l-1000"), ("adtlong2000", "ADT-l-2000")]
T13_PAIRS = [("UQ uniform - UQ windows", "UQ", "uniform-64 $-$ memory windows"),
             ("UQ uniform - UQ whole", "UQ", "uniform-64 $-$ whole clip"),
             ("OD uniform - OD windows", "OD", "uniform-32 $-$ memory windows"),
             ("OD uniform - OD anchor", "OD", "uniform-32 $-$ anchor clip"),
             ("P4D uniform - P4D chunk", "P4D", "uniform-48 $-$ chunk-and-chain")]
T13_OWN_K = {"UQ": 64, "OD": 32, "P4D": 48}


def t13_load():
    return {s: json.loads((R / "T13_review" / f"t13_{s}.json").read_text()) for s, _ in T13_SETS}


def t13_cell(b, need=1):
    """Mean difference; bold if the 95% CI excludes 0; -- if missing or below the inclusion rule."""
    if not b or b.get("mean_diff") is None or b["n"] < need or not b.get("ci95") or b["ci95"][0] is None:
        return "--"
    v = f"{b['mean_diff']:+.3f}".replace("+", "$+$").replace("-", "$-$")
    return f"\\textbf{{{v}}}" if b["ci95"][0] > 0 or b["ci95"][1] < 0 else v


T13_MARK_NOTE = (" $^\\ddagger$Regenerated predictions outside the reproduction tolerance (Point4D chunk-and-chain on"
                 " DR-300, APD $+$0.0024 vs.\\ the logged run).")


def t13_mark(model, s):
    """T13 reproduction check: the one regenerated run outside tolerance (Point4D chunk-and-chain, DR-300)."""
    return "$^\\ddagger$" if model == "P4D" and s == "dr_test300" else ""


def t13_dyn_table() -> str:
    D = t13_load()
    rows = []
    for key, model, label in T13_PAIRS:
        for sub, sl in [("dyn", "dynamic"), ("strong", "moving $\\geq$ 10\\,cm"), ("dyn@0.05", "dynamic, 0.05\\,m")]:
            cells = [t13_cell(D[s]["bootstrap"].get(f"{key} / {sub}")) + t13_mark(model, s) for s, _ in T13_SETS]
            rows.append(f"{model} & {label} & {sl} & " + " & ".join(cells) + " \\\\")
        rows.append("\\midrule")
    return ("\\begin{table*}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
            "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{lll" + "c" * len(T13_SETS) + "}\n\\toprule\n"
            "Model & Pair & Points & " + " & ".join(n for _, n in T13_SETS) + " \\\\\n\\midrule\n" +
            "\n".join(rows[:-1]) + "\n\\bottomrule\n\\end{tabular}}\n"
            "\\caption{\\textbf{Uniform-$K$ vs.\\ dense strategies on moving points} (post hoc"
            "). Mean per-sequence APD difference (standard thresholds unless stated),"
            " paired bootstrap over sequences (10k resamples); bold: 95\\% interval excludes 0. Dynamic: ground-truth"
            " path $>$ 1\\,cm; moving: maximum displacement from the frame-0 position $\\geq$ 10\\,cm; a sequence counts"
            " with $\\geq$ 20 such tracks. On PointOdyssey every dynamic track also moves $\\geq$ 10\\,cm." + T13_MARK_NOTE + "}\n"
            "\\label{tab:supp_dyn}\n\\end{table*}\n")


def t13_hard_table() -> str:
    D = t13_load()
    rows = []
    for key, model, label in T13_PAIRS:
        k = T13_OWN_K[model]
        defs = [("slide2cm", "sliding, 2\\,cm"), ("slide5cm", "sliding, 5\\,cm"), (f"hardK{k}", f"$K_\\mathrm{{ref}}{{=}}{k}$")]
        if k != 32:
            defs.append(("hardK32", "$K_\\mathrm{ref}{=}32$"))
        for sub, sl in defs:
            cells = [t13_cell(D[s]["bootstrap"].get(f"{key} / {sub}"), 3 if s == "po_test2000" else 5) + t13_mark(model, s)
                     for s, _ in T13_SETS]
            rows.append(f"{model} & {label} & {sl} & " + " & ".join(cells) + " \\\\")
        rows.append("\\midrule")
    return ("\\begin{table*}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
            "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{lll" + "c" * len(T13_SETS) + "}\n\\toprule\n"
            "Model & Pair & Hard tracks & " + " & ".join(n for _, n in T13_SETS) + " \\\\\n\\midrule\n" +
            "\n".join(rows[:-1]) + "\n\\bottomrule\n\\end{tabular}}\n"
            "\\caption{\\textbf{Hard-track APD under three definitions} (post hoc). Mean"
            " per-sequence difference uniform-$K$ $-$ dense strategy (standard thresholds); bold: 95\\% interval"
            " excludes 0; --: fewer qualifying sequences than the inclusion rule (5; PO-2000: 3; a sequence"
            " qualifies with $\\geq$ 20 hard tracks). Sliding: the mean over frames $t$ of"
            " $\\lVert x(t) - \\frac{1}{2}(x(t{-}16) + x(t{+}16))\\rVert$ of the ground truth exceeds 2 or 5\\,cm"
            " (independent of the encoded frames). $K_\\mathrm{ref}$: ground-truth linear interpolation from"
            " $K_\\mathrm{ref}$ evenly spaced frames misses by $\\geq$ 5\\,cm on average (\\cref{tab:hard} uses"
            " $K_\\mathrm{ref}{=}32$ for every model)." + T13_MARK_NOTE + "}\n\\label{tab:supp_hard_defs}\n\\end{table*}\n")


def t13_pose_table() -> str:
    D = t13_load()
    Ks = ["K16", "K32", "K64", "K128"]
    rows = []
    for s, name in T13_SETS:
        po = D[s]["pose_oracle"]
        sp = po.get("camera_speed_deg_per_frame", {})
        if s == "pstudio150":
            rows.append(f"{name} & \\multicolumn{{{len(Ks)}}}{{c}}{{static camera}} & 0.00 / 0.00 & 0\\% \\\\")
            continue
        cells = [f"{po[k]['pose']['apd3d_cam@0.05']:.2f} / {po[k]['pose']['delta2d_avg']:.2f}" for k in Ks]
        rows.append(f"{name} & " + " & ".join(cells) +
                    f" & {sp['median']:.2f} / {sp['p95']:.2f} & {100 * sp['frac_gt_1deg']:.0f}\\% \\\\")
    return ("\\begin{table}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{2.5pt}\n"
            "\\resizebox{\\columnwidth}{!}{%\n\\begin{tabular}{l" + "c" * len(Ks) + "cc}\n\\toprule\n"
            "Set & " + " & ".join(f"$K{{=}}{k[1:]}$" for k in Ks) + " & $^\\circ$/frame & $>$1$^\\circ$ \\\\\n\\midrule\n" +
            "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n"
            "\\caption{\\textbf{Per-frame camera evaluation needs camera poses at every frame} (no model; post hoc). The"
            " ground-truth camera is kept at $K$ evenly spaced frames and interpolated in between (rotation slerp,"
            " camera centre linear); true tracks mapped into each frame's camera with it. Entries: 3D APD at 0.05\\,m"
            " in each frame's camera / 2D $<\\delta_\\mathrm{avg}$ (1--16\\,px at 256-pixel width). Camera angular"
            " speed: median / 95th percentile, and share of frames above 1$^\\circ$/frame.}\n"
            "\\label{tab:supp_pose}\n\\end{table}\n")


# ---- T30 (its pre-registration; post hoc) ---------------------------------------------------------
def _s3(x):
    return f"{x:+.3f}".replace("0.", ".", 1).replace("+", "$+$").replace("-", "$-$")


def _ci_b(b, bold=True):
    """95% interval of a bootstrap record; bold if it excludes zero."""
    if not b or not b.get("ci95"):
        return "--"
    v = f"[{_s3(b['ci95'][0])}, {_s3(b['ci95'][1])}]"
    return f"\\textbf{{{v}}}" if bold and (b["ci95"][0] > 0 or b["ci95"][1] < 0) else v


T30_MET = {"all": "all", "strong": "strong", "burst": "burst", "BI_K32": "BI"}
T30A_ROWS = [("UQ windows - UQ uniform", "UQ windows $-$ uniform-64", ("all", "strong", "burst", "BI_K32")),
             ("OD windows - OD uniform", "OD windows $-$ uniform-32", ("burst", "BI_K32")),
             ("OD anchor - OD uniform", "OD anchor clip $-$ uniform-32", ("burst", "BI_K32")),
             ("4RC windows - 4RC uniform", "4RC windows $-$ uniform-128", ("burst", "BI_K32")),
             ("P4D official - P4D uniform48", "P4D chunk-and-chain $-$ uniform-48", ("burst", "BI_K32")),
             ("T28 OD", "OD anchor clip, resampled $-$ uniform-32", ("resampled_minus_uniform",)),
             ("T28 P4D", "P4D chunk-and-chain, resampled $-$ uniform-48", ("resampled_minus_uniform",)),
             ("T28 UQ win", "UQ windows, resampled $-$ uniform-64", ("resampled_minus_uniform",))]


def t30a_table() -> str:
    r = json.loads((R / "T30_stats" / "t30.json").read_text())["hot3d_by_recording"]
    rows = []
    for key, lab, mets in T30A_ROWS:
        if key == "T28 OD":
            rows.append("\\midrule")
        for m in mets:
            cs = []
            for s, _ in T25_SETS:
                v = r[s].get(f"{key} / {m}" if not key.startswith("T28") else f"{key} / {m}")
                if not v or not v["clip"]:
                    cs += ["--"] * 4
                    continue
                c, g, lo = v["clip"], v["recording"], v["lopo"]
                cs += [_s3(c["mean_diff"]), _ci_b(c), _ci_b(g), f"{_s3(lo['mean_min'])}, {_s3(lo['mean_max'])} ({lo['status_changes']})"]
            rows.append(f"{lab} & {T30_MET.get(m, 'burst')} & " + " & ".join(cs) + " \\\\")
    head = " & ".join(f"\\multicolumn{{4}}{{c}}{{{n}}}" for _, n in T25_SETS)
    sub = " & ".join(["mean & clips & recordings & one participant out"] * 2)
    return ("\\begin{table*}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{2.5pt}\n"
            "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{ll cccc cccc}\n\\toprule\n"
            f" & & {head} \\\\\nPair & Points & {sub} \\\\\n\\midrule\n" + "\n".join(rows) +
            "\n\\bottomrule\n\\end{tabular}}\n"
            "\\caption{\\textbf{HOT3D-Long by recording} (T30, post hoc). Mean paired difference with its 95\\% bootstrap"
            " interval over clips (as \\cref{tab:supp_t25}) and over recordings (HOT3D-500: 120 clips from 78 recordings"
            " of 9 participants; HOT3D-1000: 32 clips from 30 recordings, each extending a HOT3D-500 clip); bold: excludes"
            " zero. One participant out: range of the mean over the 9 cases and, in parentheses, in how many of them the"
            " interval over clips changes whether it excludes zero. Resampled: kept at uniform-$K$'s frames and"
            " interpolated (\\cref{tab:supp_t28}).}\n\\label{tab:supp_t30a}\n\\end{table*}\n")


T30B_ROWS = [("UQ", "whole clip", "UQ Whole clip - Uniform-64 + interp.", "UQ UQ whole - UQ uniform"),
             ("UQ", "memory windows", "UQ Memory windows - Uniform-64 + interp.", "UQ UQ windows - UQ uniform"),
             ("OD", "memory windows", "OD Memory windows - Uniform-32 + interp.", "OD OD windows - OD uniform"),
             ("4RC", "whole clip", "4RC Whole clip - Uniform-128 + interp.", None),
             ("4RC", "memory windows", "4RC Memory windows - Uniform-128 + interp.", "4RC 4RC windows - 4RC uniform"),
             ("P4D", "chunk-and-chain", "P4D Chunk-and-chain (official) - Uniform-48 + interp.", "P4D P4D official - P4D uniform48")]
T30B_SETS = [("po_test500", "PO-500"), ("po_test1000", "PO-1000"), ("dr_test300", "DR-300"), ("adt300", "ADT-300"),
             ("pstudio150", "PStudio"), ("drlate600", "DR-late-600"), ("adtlong1000", "ADT-l-1000"),
             ("hot3d500", "HOT3D-500"), ("hot3d1000", "HOT3D-1000"), ("po_test2000", "PO-2000"), ("adtlong2000", "ADT-l-2000")]


def t30_ni():
    """{(row index, set, stratum): bootstrap record} for T30 (b)."""
    r = json.loads((R / "T30_stats" / "t30.json").read_text())["noninferiority"]
    out = {}
    for i, (_, _, main, hot) in enumerate(T30B_ROWS):
        for s, _ in T30B_SETS:
            k = f"{hot} / {s}" if s.startswith("hot3d") else f"{main} / {s}"
            if (s.startswith("hot3d") and not hot) or k not in r:
                continue
            for st in ("all", "dyn"):
                b = r[k].get("strong" if (st == "dyn" and s.startswith("hot3d")) else st)
                if b:
                    out[(i, s, st)] = b
    return out


def t30b_table() -> str:
    ni = t30_ni()
    rows = []
    for st, lab in (("all", "all points"), ("dyn", "moving points")):
        rows.append(f"\\multicolumn{{{len(T30B_SETS) + 2}}}{{l}}{{\\emph{{{lab}}}}} \\\\")
        for i, (m, d, _, _) in enumerate(T30B_ROWS):
            cells = []
            for s, _ in T30B_SETS:
                b = ni.get((i, s, st))
                if not b:
                    cells.append("--")
                    continue
                v = _s3(b["ub95_1s"])
                cells.append(v if b["noninferior"] else f"\\textbf{{{v}}}")
            rows.append(f"{m} & {d} & " + " & ".join(cells) + " \\\\")
    hot = [b for (i, s, st), b in ni.items() if s.startswith("hot3d")]
    dmax = max(abs(b["recording_ub95_1s"] - b["ub95_1s"]) for b in hot)
    flips = sum(b["recording_noninferior"] != b["noninferior"] for b in hot)
    n = sum(1 for (i, s, st), b in ni.items() if st == "all" and s not in ("po_test2000", "adtlong2000"))
    k = sum(1 for (i, s, st), b in ni.items() if st == "all" and s not in ("po_test2000", "adtlong2000") and b["noninferior"])
    km = {m: sum(1 for (i, s, st), b in ni.items() if st == "all" and s not in ("po_test2000", "adtlong2000")
                 and b["ub95_1s"] < m) for m in (0.01, 0.005)}
    head = " & ".join(n_ for _, n_ in T30B_SETS)
    return ("\\begin{table*}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
            "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{ll" + "c" * len(T30B_SETS) + "}\n\\toprule\n"
            f"Model & Dense strategy & {head} \\\\\n\\midrule\n" + "\n".join(rows) +
            "\n\\bottomrule\n\\end{tabular}}\n"
            "\\caption{\\textbf{Non-inferiority of uniform-$K$ at the 0.012 margin} (T30, post hoc). One-sided 95\\% upper"
            " bound of the mean APD difference dense strategy $-$ uniform-$K$ (paired bootstrap over sequences, 10k"
            " resamples); below 0.012, uniform-$K$ is non-inferior at that margin; bold: not shown. Up to 1000 frames,"
            f" all points: {k} of {n} comparisons; at 0.01, the margin of the pre-registered P1, {km[0.01]}, and at 0.005, {km[0.005]}. The"
            " margin of 0.012 is itself post hoc: it is the gap that the middle-frame-query check found on PO-1000"
            " (\\cref{sec:supp:robust}), after which our claim was widened from parity to this margin. Moving points: dynamic points (path $>$ 1\\,cm), on HOT3D-Long tracks"
            " moving $\\geq$10\\,cm. With recordings as the unit on HOT3D-Long the bounds differ by at most"
            f" {dmax:.3f} and change {'no' if not flips else flips} verdict{'s' if flips != 1 else ''}.}}\n"
            "\\label{tab:supp_t30b}\n\\end{table*}\n")


def t30c_table() -> str:
    r = json.loads((R / "T30_stats" / "t30.json").read_text())["po2000"]
    seqs = sorted(next(iter(r.values())))
    rows = []
    for st, lab in (("all", "APD, all points"), ("hard", "APD, hard tracks")):
        rows.append(f"\\multicolumn{{{len(seqs) + 2}}}{{l}}{{\\emph{{{lab}}}}} \\\\")
        for name, per in r.items():
            vals = [per[c][st] if c in per else None for c in seqs]
            if all(v is None for v in vals):
                continue
            fin = [v for v in vals if v is not None]
            rows.append(f"{name.replace(' + interp.', '')} & " + " & ".join(f3(v) for v in vals) +
                        f" & {f3(sum(fin) / len(fin))} \\\\")
    head = " & ".join(c.replace("_", "\\_") for c in seqs)
    return ("\\begin{table*}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
            "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{l" + "c" * (len(seqs) + 1) + "}\n\\toprule\n"
            f"Strategy & {head} & mean \\\\\n\\midrule\n" + "\n".join(rows) +
            "\n\\bottomrule\n\\end{tabular}}\n"
            "\\caption{\\textbf{PO-2000 per sequence} (T30). APD of every strategy of \\cref{tab:main} on each of the"
            " seven sequences, over all points and on the hard tracks of \\cref{tab:hard} (--: not run).}\n\\label{tab:supp_t30c}\n\\end{table*}\n")


T30D_SETS = [("po_test1000", "PO-1000"), ("po_test2000", "PO-2000"), ("drlate600", "DR-late-600"),
             ("adtlong1000", "ADT-l-1000"), ("adtlong2000", "ADT-l-2000"), ("hot3d500", "HOT3D-500"), ("hot3d1000", "HOT3D-1000")]


def t30d_table() -> str:
    r = json.loads((R / "T30_stats" / "t30.json").read_text())["burst_other_sets"]
    rows = []
    for s_, name in T30D_SETS:
        cells = []
        for m in ("UQ", "OD"):
            for k in ("burst", "BI_K32"):
                b = r.get(f"{m} windows - {m} uniform / {k} / {s_}")
                cells.append("--" if not b else f"{_s3(b['mean_diff'])} {_ci_b(b)} ({b['wins']})")
        rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
    return ("\\begin{table*}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n"
            "\\begin{tabular}{l cc cc}\n\\toprule\n"
            " & \\multicolumn{2}{c}{UQ memory windows $-$ uniform-64} & \\multicolumn{2}{c}{OD memory windows $-$ uniform-32} \\\\\n"
            "Set & burst & BI & burst & BI \\\\\n\\midrule\n" + "\n".join(rows) +
            "\n\\bottomrule\n\\end{tabular}\n"
            "\\caption{\\textbf{The burst metric on every set} (T30 (d), post hoc outside HOT3D-Long). Mean difference,"
            " 95\\% paired bootstrap interval over sequences (bold: excludes zero) and sequences on which memory windows"
            " score higher; burst APD on burst point-frames (a sequence counts with $\\geq$100), BI as \\cref{tab:hard}."
            " Values from the runs of \\cref{tab:supp_t26}.}\n\\label{tab:supp_t30d}\n\\end{table*}\n")


# ---- Summary by evaluation protocol (post hoc; reads only the records behind the tables it cites) ---------------
# columns: (model, dense strategy, short name, T30B_ROWS index, T13/T14 pair, T09 pair, T25 pair)
SUM_COLS = [("UQ", "whole clip", "UQ whole", 0, "UQ uniform - UQ whole", "UQ whole - UQ uniform", ("UQ whole", "UQ uniform")),
            ("UQ", "memory windows", "UQ windows", 1, "UQ uniform - UQ windows", "UQ windows - UQ uniform",
             ("UQ windows", "UQ uniform")),
            ("OD", "memory windows", "OD windows", 2, "OD uniform - OD windows", "OD windows - OD uniform",
             ("OD windows", "OD uniform")),
            ("4RC", "whole clip", "4RC whole", 3, None, None, None),
            ("4RC", "memory windows", "4RC windows", 4, None, None, ("4RC windows", "4RC uniform")),
            ("OD", "anchor clip", "OD anchor", None, "OD uniform - OD anchor", "OD anchor - OD uniform",
             ("OD anchor", "OD uniform")),
            ("P4D", "chunk-and-chain", "P4D chunk", 5, "P4D uniform - P4D chunk", None, ("P4D official", "P4D uniform48"))]
SUM_SETS = [("po_test500", "PO-500"), ("po_test1000", "PO-1000"), ("po_test2000", "PO-2000"), ("dr_test300", "DR-300"),
            ("adt300", "ADT-300"), ("pstudio150", "PStudio"), ("drlate600", "DR-late-600"), ("adtlong1000", "ADT-l-1000"),
            ("adtlong2000", "ADT-l-2000"), ("hot3d500", "HOT3D-500"), ("hot3d1000", "HOT3D-1000")]
SUM_ROWS = [("World frame (first frame's camera, one global scale)", [
                ("world_all", "all points, standard thresholds"), ("world_mov", "moving points, standard thresholds"),
                ("fine_all", "all points, 0.05\\,m"), ("fine_mov", "moving points, 0.05\\,m"),
                ("mid_all", "all points, queries from the middle frame")]),
            ("Each frame's own camera", [("cam2d", "2D $<\\delta_\\mathrm{avg}$, the models' own cameras")]),
            ("Where interpolation errs (world frame)", [
                ("hard", "hard tracks, APD"), ("bi", "BI"), ("burst", "burst point-frames, APD")])]


def _neg(b):
    """dense - uniform record -> uniform - dense."""
    if not b or b.get("mean_diff") is None or not b.get("ci95") or b["ci95"][0] is None:
        return None
    return {"n": b["n"], "mean_diff": -b["mean_diff"], "ci95": [-b["ci95"][1], -b["ci95"][0]]}


def _pos(b):
    if not b or b.get("mean_diff") is None or not b.get("ci95") or b["ci95"][0] is None:
        return None
    return b


def _logged_diff(model, uni, dense, key, sub):
    """uniform - dense over the logged per-sequence metrics of the runs of tab:main (bootstrap of ff3d.eval.hard_tracks)."""
    from ff3d.eval.hard_tracks import bootstrap
    runs = {name: special.get(key, default) for name, m, special, default in STRATS if m == model}
    ru, rd = runs.get(uni), runs.get(dense)
    if not ru or not rd or "n/r" in (ru, rd):
        return None
    fu, fd = R / ru / f"metrics_{key}.json", R / rd / f"metrics_{key}.json"
    if not fu.exists() or not fd.exists():
        return None
    A, B = (json.loads(f.read_text())["per_sequence"] for f in (fu, fd))
    return _pos(bootstrap([A[q].get(sub, {}).get("APD", np.nan) - B[q].get(sub, {}).get("APD", np.nan)
                         for q in sorted(set(A) & set(B))]))


def summary_records() -> dict:
    """{(row, column index, set): uniform-K - strategy record with a 95% interval}."""
    ni = t30_ni()
    t13 = t13_load()
    t09 = json.loads((R / "T09_hard_tracks" / "hard_tracks.json").read_text())
    t10h = json.loads((R / "T10_stats" / "hard_tracks.json").read_text())
    t14 = json.loads((R / "T14_score" / "t14.json").read_text())
    t25 = json.loads((R / "T25_final" / "t25.json").read_text())
    t30d = json.loads((R / "T30_stats" / "t30.json").read_text())["burst_other_sets"]
    out = {}

    def put(row, j, s, b):
        if b:
            out[(row, j, s)] = b
    for j, (model, _, _, i30, p13, p09, p25) in enumerate(SUM_COLS):
        for s, _ in SUM_SETS:
            hot = s.startswith("hot3d")
            if hot:   # HOT3D-Long: the per-clip values of tab:supp_t25
                ps = t25[s]["per_sequence"]
                for row, k in (("fine_all", "all@0.05"), ("fine_mov", "strong@0.05"), ("bi", "BI_K32"), ("burst", "burst")):
                    put(row, j, s, _neg(_boot(ps, *p25, k)) if p25 else None)
            for row, st in (("world_all", "all"), ("world_mov", "dyn")):
                if i30 is not None:
                    put(row, j, s, _neg(ni.get((i30, s, st))))
                elif hot:
                    put(row, j, s, _neg(_boot(t25[s]["per_sequence"], *p25, "all" if st == "all" else "strong")))
                else:
                    put(row, j, s, _logged_diff(model, "Uniform-32 + interp.", "Anchor clip (official)", s, st))
            if hot:
                continue
            if p13 and s in t13:
                for row, k in (("fine_all", "all@0.05"), ("fine_mov", "dyn@0.05")):
                    put(row, j, s, _pos(t13[s]["bootstrap"].get(f"{p13} / {k}")))
            if p13 and s in t14:
                d = t14[s]["pairs"].get(p13)
                put("cam2d", j, s, _pos(d["delta2d_avg"]) if d else None)
            if s in t09:
                for row, k in (("hard", "apd_hard_ge5cm"), ("bi", "bi")):
                    if p09:
                        put(row, j, s, _neg(t09[s]["bootstrap"].get(f"{p09} / {k}")))
                    elif model == "4RC" and p25 and s in t10h:
                        put(row, j, s, _neg(_boot(t10h[s]["per_sequence"], "4RC windows", "4RC uniform", k)))
            if model in ("UQ", "OD") and p09 and "windows" in p09:
                for row, k in (("burst", "burst"), ("bi", "BI_K32")):
                    if row == "bi" and s in t09:
                        continue
                    put(row, j, s, _neg(t30d.get(f"{model} windows - {model} uniform / {k} / {s}")))
    mid = {0: "uq_uniform_vs_whole", 1: "uq_uniform_vs_memwin", 2: "od_uniform_vs_memwin"}
    for j, stem in mid.items():
        for s in ("po_test1000", "drlate600", "adt300"):
            f = R / "T07_B_bootstrap" / f"{s}_{stem}.json"
            if f.exists():
                put("mid_all", j, s, _pos(json.loads(f.read_text())["sets"][s]["APD"]))
    return out


def summary_table() -> str:
    rec = summary_records()
    sname = dict(SUM_SETS)
    lines = []
    for group, rows in SUM_ROWS:
        lines.append(f"\\multicolumn{{{len(SUM_COLS) + 2}}}{{l}}{{\\emph{{{group}}}}} \\\\")
        for row, lab in rows:
            cells, worse = [], []
            for j, col in enumerate(SUM_COLS):
                bs = [(s, rec[(row, j, s)]) for s, _ in SUM_SETS if (row, j, s) in rec]
                if not bs:
                    cells.append("--")
                    continue
                up = sum(b["ci95"][0] > 0 for _, b in bs)
                dn = [s for s, b in bs if b["ci95"][1] < 0]
                cells.append(f"{up}/{len(bs) - up - len(dn)}/{len(dn)}")
                if dn:
                    worse.append(f"{col[2]}: " + ", ".join(sname[s] for s in dn))
            lines.append(f"\\quad {lab} & " + " & ".join(cells) + " & " + ("; ".join(worse) or "none") + " \\\\")
    head = ("Protocol & " + " & ".join(c[0] for c in SUM_COLS) + " & uniform-$K$ worse on \\\\\n & "
            + " & ".join(c[1] for c in SUM_COLS) + " & \\\\\n")
    return ("\\begin{table*}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
            "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{l" + "c" * len(SUM_COLS) + "p{6.2cm}}\n\\toprule\n"
            + head + "\\midrule\n" + "\n".join(lines) +
            "\n\\bottomrule\n\\end{tabular}}\n"
            "\\caption{\\textbf{Where uniform-$K$ wins and loses, by evaluation protocol} (post hoc summary of paired"
            " comparisons reported elsewhere; no new model run). Each cell counts the sets on which uniform-$K$ of the"
            " same model ($K{=}64$ UQ, 32 OD, 128 4RC, 48 P4D) is better / not distinguishable / worse than the strategy"
            " of the column: the 95\\% paired bootstrap interval over sequences (10k resamples) of uniform-$K$ $-$"
            " strategy lies above zero / includes zero / lies below zero. An interval that includes zero does not show"
            " equivalence, and intervals are not corrected for multiple comparisons. A set counts when the comparison"
            " was run and has an interval; --: not evaluated. Sets: PO-500/1000/2000, DR-300, ADT-300, PStudio-150,"
            " DR-late-600, ADT-long-1000/2000, HOT3D-500/1000. Moving points: path $>$1\\,cm, on HOT3D-Long tracks"
            " moving $\\geq$10\\,cm. Sources: standard thresholds \\cref{tab:supp_t30b} (OpenD4RT's anchor clip from the"
            " logged per-sequence values of \\cref{tab:main}); 0.05\\,m the records behind \\cref{tab:supp_dyn}, from"
            " regenerated predictions; middle-frame queries \\cref{tab:supp_midquery}; each frame's camera"
            " \\cref{tab:supp_t14}; hard tracks and BI \\cref{tab:hard} (4RC from its logged per-sequence values), the"
            " sets where hard tracks are numerous; burst point-frames and BI on ADT-long \\cref{tab:supp_t30d}"
            " (rebuilt query sample, \\cref{tab:supp_m03}); HOT3D-Long \\cref{tab:supp_t25}.}\n"
            "\\label{tab:supp_summary}\n\\end{table*}\n")


# ---- T29 (its pre-registration) --------------------------------------------------------------------
T29_ROWS = [("official", "official: frames $t{-}30$\\ldots$t{-}1$"), ("shifted", "shifted: 30 consecutive, 100 frames away"),
            ("strided", "strided: $t{-}4j$, $j{=}1\\ldots30$")]


def t29_table() -> str:
    r = json.loads((R / "T29_score" / "t29.json").read_text())
    rows = []
    for s_, name in T25_SETS:
        S = r[s_]["summary"]
        rows.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{name}}} (spread burst APD {S['means']['spread']['burst']:.3f})}} \\\\")
        for rule, lab in T29_ROWS:
            b = S[f"{rule} - spread / burst"]
            ba, al = S[f"{rule} - spread / burst_aligned"]["clip"], S[f"{rule} - spread / all"]["clip"]
            rows.append(f"{lab} & {_s3(b['clip']['mean_diff'])} {_ci_b(b['clip'])} ({b['clip']['wins']}) & {_ci_b(b['recording'])}"
                        f" & {_s3(ba['mean_diff'])} {_ci_b(ba)} & {_s3(al['mean_diff'])} {_ci_b(al)} \\\\")
    dev = max(abs(r[s_]["summary"]["gate"][k]) for s_, _ in T25_SETS for k in ("official_vs_T28_resampled", "spread_vs_uniform32"))
    pre = r["preregistered"]
    ok = lambda k: "held" if pre[k]["confirmed"] else "failed"   # noqa: E731
    return ("\\begin{table*}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n"
            "\\begin{tabular}{l cccc}\n\\toprule\n"
            "Context of the clip for target $t$ & burst, over clips & over recordings & burst, scale-aligned & all point-frames \\\\\n"
            "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
            "\\caption{\\textbf{Which context helps OpenD4RT on burst point-frames} (T29, pre-registered on HOT3D-1000; P-T29a "
            + ok("P-T29a") + ", P-T29b " + ok("P-T29b") + "). Each uniform-32 frame $t$ is predicted from its own 32-frame clip:"
            " frame 0, $t$ and 30 frames under the rule, then interpolated as uniform-32. Entries: APD difference to the"
            " spread clip (uniform-32's own frames): mean, 95\\% paired bootstrap interval over clips (bold: excludes zero)"
            " and clips on which the rule scores higher; the interval over recordings; burst APD with each clip's prediction"
            " scaled through its frame-0 prediction (no ground truth); APD over all point-frames. The official and spread"
            " rules reproduce the logged runs of T28 to within "
            + (f"$10^{{{int(np.floor(np.log10(dev))) + 1}}}$" if dev > 0 else "0") + " burst APD."
            "}\n\\label{tab:supp_t29}\n\\end{table*}\n")


if __name__ == "__main__":
    main()
