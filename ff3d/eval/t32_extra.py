"""T32 secondary analyses, reported without prediction (its pre-registration, Step 2): Point4D memory windows
against Point4D's chunk-and-chain mode and uniform-48 on
  - hard tracks and BI (the T09 protocol) on PO-500/1000/2000 and DR-late-600; the references' predictions are no
    longer on disk, so they are paired through their logged per-sequence values (T09, T12; same ground truth, same
    frame-0 queries, same definitions), and
  - HOT3D-Long burst APD, BI, strong tracks and all points (the T25 scorer) against the R5 predictions.
Paired bootstrap over sequences (10k, seed 0), memory windows minus reference.
  python -m ff3d.eval.t32_extra --out <dir>      (run from the repository root, via scripts/launch.sh)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import ff3d.eval.t25 as t25
from ff3d.eval.hard_tracks import bootstrap

MW = {"po_test500": "T32_test_2", "po_test1000": "T32_test_3", "po_test2000": "T32_test_1", "drlate600": "T32_test_3",
      "hot3d500": "T32_test_1", "hot3d1000": "T32_test_2"}
HARD_SETS = {"po_test500": ("data/po_long/test_T500", 500), "po_test1000": ("data/po_long/test_T1000", 1000),
             "po_test2000": ("data/po_long/test_T2000", 2000), "drlate600": ("data/dr_long/test_late_T600", 600)}
LOGGED = {"P4D chunk-and-chain": ("results/runs/test/T09_hard_tracks/hard_tracks.json", "P4D chunk-and-chain"),
          "P4D uniform-48": ("results/runs/test/T12_stats/hard_tracks.json", "P4D uniform-48")}
HARD_KEYS = ("apd_all", "apd_hard_ge5cm", "apd_hard_ge20cm", "bi")


def pair(A: dict, B: dict, keys) -> dict:
    out = {}
    common = sorted(set(A) & set(B))
    for k in keys:
        out[k] = bootstrap([A[q][k] - B[q][k] for q in common if A[q].get(k) is not None and B[q].get(k) is not None])
    return out


def hard(out: Path) -> dict:
    spec = {s: {"gt": g, "T": T, "runs": {"P4D windows": f"runs/test/{MW[s]}/memwin"}} for s, (g, T) in HARD_SETS.items()}
    (out / "hard_spec.json").write_text(json.dumps(spec, indent=1))
    subprocess.run([sys.executable, "-m", "ff3d.eval.hard_tracks", "--spec", str(out / "hard_spec.json"),
                    "--out", str(out / "hard")], check=True)
    new = json.loads((out / "hard" / "hard_tracks.json").read_text())
    res = {}
    for s in HARD_SETS:
        A = new[s]["per_sequence"]["P4D windows"]
        res[s] = {"summary": new[s]["summary"]["P4D windows"], "counts": new[s]["counts"], "vs": {}}
        for ref, (f, lab) in LOGGED.items():
            B = json.loads(Path(f).read_text())[s]["per_sequence"][lab]
            res[s]["vs"][ref] = pair(A, B, HARD_KEYS)
    return res


def burst() -> dict:
    res = {}
    for name, (g, T) in t25.SETS.items():
        t25.RUNS = {"P4D windows": f"{MW[name]}/memwin", "P4D official": "R5_p4d/official",
                    "P4D uniform48": "R5_p4d/uniform48"}
        per = t25.run_set(name, g, T)
        res[name] = {"summary": {lab: {"n": len(d), **{k: t25._mean([v.get(k) for v in d.values()]) for k in t25.KEYS}}
                                 for lab, d in per.items()},
                     "vs": {ref: pair(per["P4D windows"], per[ref], t25.KEYS) for ref in ("P4D official", "P4D uniform48")
                            if ref in per and "P4D windows" in per}}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"hard": hard(out), "burst": burst()}
    (out / "t32_extra.json").write_text(json.dumps(res, indent=1))
    for part, sets in res.items():
        for s, r in sets.items():
            for ref, ks in r["vs"].items():
                for k, b in ks.items():
                    if b.get("ci95"):
                        print(f"{part} {s:12s} windows - {ref:20s} {k:16s} {b['mean_diff']:+.4f} "
                              f"[{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}] {b['wins']}", flush=True)


if __name__ == "__main__":
    main()
