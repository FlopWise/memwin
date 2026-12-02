"""T30 (its pre-registration): (a) HOT3D-Long by recording and leave one participant out, (b) one-sided
non-inferiority bounds of uniform-K at the 0.012 margin, (c) PO-2000 per sequence. Logged per-clip values only.
  python -m ff3d.eval.t30 --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ff3d.eval.cluster_boot import clip_boot, cluster_boot, leave_one_out
import ff3d.eval.paper_tables as pt
from ff3d.eval.paper_tables import SETS_MAIN, STRATS, STRATS_4RC, T25_PAIRS

MARGIN = 0.012
HOT3D = ("hot3d500", "hot3d1000")
T25_KEYS = ("all", "strong", "burst", "BI_K32")
T28_KEYS = ("OD", "P4D", "UQ win", "OD win")
# per model: uniform-K strategy and the dense strategies it is compared with (Tab. 1 names)
NI = {"UQ": ("Uniform-64 + interp.", ("Whole clip", "Memory windows")),
      "OD": ("Uniform-32 + interp.", ("Memory windows",)),
      "4RC": ("Uniform-128 + interp.", ("Whole clip", "Memory windows")),
      "P4D": ("Uniform-48 + interp.", ("Chunk-and-chain (official)",))}
NI_HOT3D = {"UQ": ("UQ uniform", ("UQ whole", "UQ windows")), "OD": ("OD uniform", ("OD windows",)),
            "4RC": ("4RC uniform", ("4RC windows",)), "P4D": ("P4D uniform48", ("P4D official",))}
T09_LAB = {("UQ", "Uniform-64 + interp."): "UQ uniform", ("UQ", "Memory windows"): "UQ windows",
           ("OD", "Uniform-32 + interp."): "OD uniform", ("OD", "Memory windows"): "OD windows",
           ("OD", "Anchor clip (official)"): "OD anchor", ("P4D", "Chunk-and-chain (official)"): "P4D chunk-and-chain"}


def pair_diffs(A, B, k):
    return {c: A[c][k] - B[c][k] for c in A if c in B and A[c].get(k) is not None and B[c].get(k) is not None}


def hot3d_by_recording():
    r = json.loads((pt.R / "T25_final" / "t25.json").read_text())
    t28 = json.loads((pt.R / "T28_score_b" / "t28.json").read_text())
    out = {}
    for s in HOT3D:
        per, o = r[s]["per_sequence"], {}
        for a, b, lab in T25_PAIRS:
            if a not in per or b not in per:
                continue
            for k in T25_KEYS:
                d = pair_diffs(per[a], per[b], k)
                o[f"{a} - {b} / {k}"] = {"clip": clip_boot(d), "recording": cluster_boot(d), "lopo": leave_one_out(d)}
        pc = t28[s]["per_clip"]
        for key in T28_KEYS:
            for lab, f in (("adv", lambda x: x["off"] - x["uni"]), ("resampled_minus_uniform", lambda x: x["res"] - x["uni"])):
                d = {c: (f(v[key]) if v.get(key) and v[key].get("off") is not None and v[key].get("res") is not None
                         and v[key].get("uni") is not None else None) for c, v in pc.items()}
                o[f"T28 {key} / {lab}"] = {"clip": clip_boot(d), "recording": cluster_boot(d), "lopo": leave_one_out(d)}
        out[s] = o
    return out


def _per_seq(run, key):
    f = pt.R / run / f"metrics_{key}.json"
    return json.loads(f.read_text())["per_sequence"] if f.exists() else None


def noninferiority():
    strats = {(m, n): (sp, d) for n, m, sp, d in STRATS + STRATS_4RC}
    out = {}
    for model, (uni, dense) in NI.items():
        for key, _ in SETS_MAIN:
            spu, du = strats[(model, uni)]
            ru = spu.get(key, du)
            U = _per_seq(ru, key) if ru and ru != "n/r" else None
            if U is None:
                continue
            for dn in dense:
                spd, dd = strats[(model, dn)]
                rd = spd.get(key, dd)
                D = _per_seq(rd, key) if rd and rd != "n/r" else None
                if D is None:
                    continue
                res = {}
                for stratum in ("all", "dyn"):
                    d = {c: D[c][stratum]["APD"] - U[c][stratum]["APD"] for c in D if c in U
                         and D[c].get(stratum) and U[c].get(stratum)}
                    b = clip_boot(d)
                    res[stratum] = b and {**b, "noninferior": b["ub95_1s"] < MARGIN}
                out[f"{model} {dn} - {uni} / {key}"] = res
    r = json.loads((pt.R / "T25_final" / "t25.json").read_text())
    for s in HOT3D:
        per = r[s]["per_sequence"]
        for model, (uni, dense) in NI_HOT3D.items():
            for dn in dense:
                if dn not in per or uni not in per:
                    continue
                res = {}
                for stratum in ("all", "strong"):
                    d = pair_diffs(per[dn], per[uni], stratum)
                    b, c = clip_boot(d), cluster_boot(d)
                    res[stratum] = b and {**b, "noninferior": b["ub95_1s"] < MARGIN,
                                          "recording_ub95_1s": c["ub95_1s"], "recording_noninferior": c["ub95_1s"] < MARGIN}
                out[f"{model} {dn} - {uni} / {s}"] = res
    return out


def po2000_per_sequence():
    hard = json.loads((pt.R / "T09_hard_tracks" / "hard_tracks.json").read_text())["po_test2000"]["per_sequence"]
    out = {}
    for n, m, sp, d in STRATS + STRATS_4RC:
        run = sp.get("po_test2000", d)
        P = _per_seq(run, "po_test2000") if run and run != "n/r" else None
        if P is None:
            continue
        lab = T09_LAB.get((m, n))
        out[f"{m} {n}"] = {c: {"all": v["all"]["APD"], "dyn": v["dyn"]["APD"],
                               "hard": (hard[lab][c].get("apd_hard_ge5cm") if lab in hard and c in hard[lab] else None)}
                           for c, v in P.items()}
    return out


def burst_other_sets():
    """(d): windows - uniform-K burst APD and BI on the T26 sets (post hoc, logged per-sequence values)."""
    t = json.loads((pt.R / "T26_full" / "t26.json").read_text())["sets"]
    out = {}
    for s, v in t.items():
        P = v["per_sequence"]
        for m in ("UQ", "OD"):
            for k in ("burst", "BI_K32"):
                d = pair_diffs(P[f"{m} windows"], P[f"{m} uniform"], k)
                out[f"{m} windows - {m} uniform / {k} / {s}"] = clip_boot(d)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/runs/test", help="logged runs (as ff3d.eval.paper_tables --root)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    pt.R = Path(args.root)
    out = Path(args.out)
    res = {"hot3d_by_recording": hot3d_by_recording(), "noninferiority": noninferiority(), "po2000": po2000_per_sequence(),
           "burst_other_sets": burst_other_sets()}
    for s, o in res["hot3d_by_recording"].items():
        for k, v in o.items():
            c, g, l = v["clip"], v["recording"], v["lopo"]
            if c:
                print(f"{s} {k:44s} {c['mean_diff']:+.4f} clip [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] rec "
                      f"[{g['ci95'][0]:+.4f}, {g['ci95'][1]:+.4f}] ({g['n_clusters']}) lopo [{l['mean_min']:+.4f}, "
                      f"{l['mean_max']:+.4f}] changes {l['status_changes']}", flush=True)
    for k, v in res["noninferiority"].items():
        a = v.get("all")
        if a:
            print(f"NI {k:60s} mean {a['mean_diff']:+.4f} ub95 {a['ub95_1s']:+.4f} {'NI' if a['noninferior'] else '--'}"
                  + (f" rec ub95 {a['recording_ub95_1s']:+.4f}" if "recording_ub95_1s" in a else ""), flush=True)
    for k, b in res["burst_other_sets"].items():
        if b:
            print(f"D {k:50s} {b['mean_diff']:+.4f} [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}] wins {b['wins']}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "t30.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
