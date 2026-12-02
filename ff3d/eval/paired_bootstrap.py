"""Paired comparison of two methods over the same sequences: mean per-sequence difference and a bootstrap 95% CI.

Reads per-sequence metrics written by ff3d.eval.score_tracks (metrics_<set>.json -> per_sequence[seq]["all"][metric])
and resamples sequences with replacement (seed fixed). Only sequences present in both files are used.
Usage: python -m ff3d.eval.paired_bootstrap --a runs/test/T01_uq_memwin --b runs/test/T01_uq_whole \
           --sets po_test1000 po_test500 --metrics APD EPE Survival --out <json>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def paired(a: dict, b: dict, metric: str, n_boot: int, rng: np.random.Generator) -> dict:
    seqs = sorted(set(a) & set(b))
    d = np.array([a[s]["all"][metric] - b[s]["all"][metric] for s in seqs], float)
    d = d[np.isfinite(d)]
    idx = rng.integers(0, len(d), (n_boot, len(d)))
    boot = d[idx].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"n": int(len(d)), "mean_diff": float(d.mean()), "ci95": [float(lo), float(hi)],
            "frac_seq_a_better": float((d > 0).mean() if metric != "EPE" else (d < 0).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="run dir of method A")
    ap.add_argument("--b", required=True, help="run dir of method B (reference)")
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--metrics", nargs="+", default=["APD", "EPE", "Survival"])
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    res = {"a": args.a, "b": args.b, "n_boot": args.n_boot, "seed": args.seed, "sets": {}}
    for s in args.sets:
        A = json.loads((Path(args.a) / f"metrics_{s}.json").read_text())["per_sequence"]
        B = json.loads((Path(args.b) / f"metrics_{s}.json").read_text())["per_sequence"]
        res["sets"][s] = {m: paired(A, B, m, args.n_boot, rng) for m in args.metrics}
        r = res["sets"][s]["APD"]
        print(f"{s:12s} APD diff {r['mean_diff']:+.4f} CI [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] "
              f"n={r['n']} A better on {r['frac_seq_a_better']:.0%} of sequences", flush=True)
    Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
