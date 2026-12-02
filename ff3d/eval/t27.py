"""T27 (its pre-registration): K_int (ground truth), K_sat (model), Auto-K (self-error, no ground truth), UniQuery4R.
  python -m ff3d.eval.t27 --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from ff3d.data import tapvid_npz
from ff3d.eval.t13 import oracle
from ff3d.eval.t20 import keep_frames
from ff3d.eval.t26 import self_error
from ff3d.metrics.track3d import THRESHOLDS_M

LADDER = (8, 16, 32, 64, 128, 256)
AUTO = (16, 32, 64, 128, 256)
TAUS = (0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64)
VAL = ("valA500", "valA1000")
TEST = ("po_test1000", "po_test2000", "drlate600", "adtlong1000", "hot3d500", "hot3d1000")
R = Path("runs/test/T27_uq")


def load(name, cfg):
    rows = {}
    apd = {K: json.loads((R / f"K{K}" / f"metrics_{name}.json").read_text())["per_sequence"] for K in LADDER if (R / f"K{K}" / f"metrics_{name}.json").exists()}
    if len(apd) < len(LADDER):
        return None
    for f in sorted(Path(cfg["gt"]).glob("*.npz")):
        if f.stem not in apd[256]:
            continue
        seq = tapvid_npz.load(str(f), cfg["T"], decode_all=False)
        q = np.load(R / "K256" / "pred" / name / f.name)["query_idx"]
        gt = seq.tracks_ref0[:, q].astype(np.float64)
        dyn = np.nansum(np.linalg.norm(np.diff(gt, axis=0), axis=-1), axis=0) > 0.01
        sub = gt[:, dyn] if dyn.any() else gt
        ora = {K: float(np.mean([(np.linalg.norm(oracle(sub, K) - sub, axis=-1) < t).mean() for t in THRESHOLDS_M])) for K in LADDER}
        a = {K: apd[K][f.stem]["all"]["APD"] for K in LADDER}
        e = {K: float(np.median(self_error(np.load(R / f"K{K}" / "pred" / name / f.name)["traj"].astype(np.float64), keep_frames(cfg["T"], K)).max(0))) for K in AUTO}
        K_int = next((K for K in LADDER if ora[K] >= 0.95), 512)
        K_sat = next(K for K in LADDER if a[K] >= a[256] - 0.005)
        rows[f.stem] = {"K_int": K_int, "K_sat": K_sat, "apd": {str(k): v for k, v in a.items()}, "oracle": {str(k): v for k, v in ora.items()}, "self": {str(k): v for k, v in e.items()}}
    return rows


def autok(row, tau):
    for K in AUTO:
        if row["self"][str(K)] <= tau:
            return K
    return 256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="configs/t26_spec.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    spec = json.loads(Path(a.spec).read_text())
    data = {n: load(n, spec[n]) for n in VAL + TEST}
    val = [r for n in VAL for r in data[n].values()]
    goal = np.mean([r["apd"]["256"] for r in val]) - 0.005
    cand = {t: (float(np.mean([autok(r, t) for r in val])), float(np.mean([r["apd"][str(autok(r, t))] for r in val]))) for t in TAUS}
    adm = [t for t, v in cand.items() if v[1] >= goal]
    tau = min(adm, key=lambda t: cand[t][0]) if adm else None
    res = {"tau": tau, "val_candidates": cand, "val_goal": goal, "sets": {}}
    pooled = []
    for n in TEST:
        if not data[n]:
            continue
        rows = list(data[n].values())
        pooled += rows
        ks = [autok(r, tau) for r in rows] if tau is not None else None
        res["sets"][n] = {"n": len(rows), "rho": float(spearmanr([r["K_int"] for r in rows], [r["K_sat"] for r in rows]).statistic),
                          "K_int_mean": float(np.mean([r["K_int"] for r in rows])), "K_sat_mean": float(np.mean([r["K_sat"] for r in rows])),
                          "apd": {str(K): float(np.mean([r["apd"][str(K)] for r in rows])) for K in LADDER},
                          "auto": None if ks is None else {"mean_K": float(np.mean(ks)), "apd": float(np.mean([r["apd"][str(k)] for r, k in zip(rows, ks)]))}}
    res["rho_pooled"] = float(spearmanr([r["K_int"] for r in pooled], [r["K_sat"] for r in pooled]).statistic)
    rho5 = res["sets"].get("hot3d500", {}).get("rho")
    res["P-T27a"] = {"rho_pooled": res["rho_pooled"], "rho_hot3d500": rho5, "confirmed": res["rho_pooled"] >= 0.5 and rho5 is not None and rho5 >= 0.4}
    b = {}
    for n in ("hot3d500", "hot3d1000"):
        s = res["sets"].get(n)
        if s and s["auto"]:
            d = s["auto"]["apd"] - s["apd"]["64"]
            b[n] = {"apd_minus_k64": d, "mean_K": s["auto"]["mean_K"], "holds": (d >= -0.005 and s["auto"]["mean_K"] < 64) or (d >= 0.005 and s["auto"]["mean_K"] <= 128)}
    res["P-T27b"] = {"cases": b, "confirmed": bool(b) and all(v["holds"] for v in b.values())}
    print(json.dumps({k: v for k, v in res.items() if k != "val_candidates"}, indent=1))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "t27.json").write_text(json.dumps({"summary": res, "clips": data}, indent=1))


if __name__ == "__main__":
    main()
