"""T25 (its pre-registration, amendment A1): all strategies on HOT3D-Long; predictions P-T25b, c', d, e.
  python -m ff3d.eval.t25 --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ff3d.data import tapvid_npz
from ff3d.eval.hard_tracks import bootstrap
from ff3d.eval.t13 import _mean, sequence_masks
from ff3d.eval.t26 import metrics

RUNS = {"UQ uniform": "R5_uq/uniform", "UQ windows": "R5_uq/windows", "UQ whole": "R5_uq/whole", "OD uniform": "R5_od/uniform", "OD windows": "R5_od/windows",
        "OD anchor": "R5_od/anchor", "4RC uniform": "R5_arc/uniform", "4RC windows": "R5_arc/windows", "P4D official": "R5_p4d/official", "P4D uniform48": "R5_p4d/uniform48"}
SETS = {"hot3d500": ("data/hot3d/T500", 500), "hot3d1000": ("data/hot3d/T1000", 1000)}
KEYS = ("all", "strong", "slide2cm", "burst", "BI_K32", "Survival", "all_EPE")


def run_set(name, gt_dir, T):
    per = {}
    for f in sorted(Path(gt_dir).glob("*.npz")):
        seq = None
        for lab, r in RUNS.items():
            p = Path("runs/test") / r / "pred" / name / f.name
            if not p.exists():
                continue
            P = np.load(p)
            if seq is None:
                seq = tapvid_npz.load(str(f), T, decode_all=False)
                q0 = P["query_idx"]
                gt = seq.tracks_ref0[:, q0].astype(np.float64)
                masks, oerr = sequence_masks(gt)
            assert np.array_equal(P["query_idx"], q0), (name, f.stem, lab)
            per.setdefault(lab, {})[f.stem] = metrics(gt, P["traj"].astype(np.float64), masks, oerr)
    return per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    res = {}
    for name, (g, T) in SETS.items():
        per = run_set(name, g, T)
        boots = {}
        for m in ("UQ", "OD", "4RC"):
            for a, b in ((f"{m} windows", f"{m} uniform"), (f"{m} whole", f"{m} uniform"), (f"{m} anchor", f"{m} uniform")):
                if a in per and b in per:
                    common = sorted(set(per[a]) & set(per[b]))
                    for k in KEYS:
                        d = [per[a][q][k] - per[b][q][k] for q in common if k in per[a][q] and k in per[b][q]]
                        boots[f"{a} - {b} / {k}"] = bootstrap(d)
        res[name] = {"summary": {lab: {"n": len(d), **{k: _mean([v.get(k) for v in d.values()]) for k in KEYS}} for lab, d in per.items()},
                     "bootstrap": boots, "per_sequence": per}
        print(name, json.dumps(res[name]["summary"], indent=0), flush=True)
        for k, v in boots.items():
            if v and v.get("ci95"):
                print(f"{name} {k:44s} {v['mean_diff']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] {v['wins']}", flush=True)
    d = lambda s, m, k: (res[s]["bootstrap"].get(f"{m} windows - {m} uniform / {k}") or {})  # noqa: E731
    B = {m: d("hot3d1000", m, "BI_K32") for m in ("UQ", "OD", "4RC")}
    C = {m: d("hot3d1000", m, "burst") for m in ("UQ", "OD")}
    D = {m: d("hot3d500", m, "all") for m in ("UQ", "OD", "4RC")}
    E = {m: d("hot3d500", m, "strong") for m in ("UQ", "OD", "4RC")}
    res["preregistered"] = {
        "P-T25b": {"cases": B, "confirmed": all((v.get("mean_diff") or -1) > 0 for v in B.values()) and sum(bool(v.get("ci95") and v["ci95"][0] > 0) for v in B.values()) >= 2},
        "P-T25c'": {"cases": C, "confirmed": all((v.get("mean_diff") or -1) > 0 for v in C.values())},
        "P-T25d": {"cases": D, "confirmed": all(v.get("mean_diff") is not None and -v["mean_diff"] >= -0.012 for v in D.values())},
        "P-T25e": {"cases": E, "confirmed": all(v.get("mean_diff") is not None and -v["mean_diff"] >= -0.012 for v in E.values())}}
    print(json.dumps({k: v["confirmed"] for k, v in res["preregistered"].items()}), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "t25.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
