"""T24 (its pre-registration): uniform-K tracks plus lambda times the memory windows' high-frequency residual
R = s X_w - sub_K(s X_w) (sub_K at uniform-K's encoded frames, T20's `sub_interp`), s = median |X_u| / |X_w|.

  select: per model, lambda on PO-valA-500 / -1000 (admissible: all-track APD >= uniform - 0.005; highest hardK32 APD,
          ties -> smaller lambda; no test if the gain on hardK32 is < 0.005) -> <out>/selected.json
  test:   the selected lambda on the nine Tab. 1 sets (configs/t20_spec.json), pairs fused - uniform / - windows,
          pre-registered checks P-T24a/b/c -> <out>/t24.json
  python -m ff3d.eval.t24 select --out runs/test/T24_select
  python -m ff3d.eval.t24 test --select runs/test/T24_select/selected.json --out <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ff3d.data import tapvid_npz
from ff3d.eval.hard_tracks import bi_of, bootstrap
from ff3d.eval.t13 import MARGIN, _mean, sequence_masks, subset_metrics
from ff3d.eval.t20 import K_OF, keep_frames, sub_interp
from ff3d.metrics.track3d import median_scale, survival

MODELS = ("UQ", "OD", "4RC")
LAMBDAS = (0.25, 0.5, 0.75, 1.0)
KEYS = ("all", "dyn", "strong", "slide2cm", "hardK32", "BI_K32", "Survival", "all_EPE")
VAL = {"valA500": ("data/po_long/valA_T500", 500), "valA1000": ("data/po_long/valA_T1000", 1000)}
VAL_RUNS = {"UQ uniform": "runs/test/T23_select_uq/M1", "UQ windows": "runs/test/T23_select_uq/windows",
            "OD uniform": "runs/test/T23_select_od/M1", "OD windows": "runs/test/T23_select_od/windows",
            "4RC uniform": "runs/test/T10_select/uniform128", "4RC windows": "runs/test/T10_select/memwin_L16_M8"}


def fuse(Xu: np.ndarray, Xw: np.ndarray, K: int, lam: float) -> np.ndarray:
    T = len(Xu)
    ok = np.isfinite(Xu).all(-1) & np.isfinite(Xw).all(-1)
    nu, nw = np.linalg.norm(Xu[ok], axis=-1), np.linalg.norm(Xw[ok], axis=-1)
    s = float(np.median(nu[nw > 0] / nw[nw > 0]))
    R = s * Xw - sub_interp(s * Xw, keep_frames(T, K))
    return Xu + lam * np.where(np.isfinite(R), R, 0.0)


def metrics(gt: np.ndarray, pred: np.ndarray, masks: dict, oerr: dict) -> dict:
    valid = np.isfinite(gt).all(-1) & np.isfinite(pred).all(-1)
    sc = median_scale(np.nan_to_num(pred), np.nan_to_num(gt), valid)
    err = np.where(valid, np.linalg.norm(sc * np.nan_to_num(pred) - np.nan_to_num(gt), axis=-1), np.nan)
    r = {"Survival": survival(err)}
    for k in ("all", "dyn", "strong", "slide2cm", "hardK32"):
        subset_metrics(err, masks[k], k, r)
    r["BI_K32"], _ = bi_of(err, oerr[32])
    return r


def run_set(gt_dir: str, T: int, name: str, runs: dict, lams: dict) -> dict:
    """lams: model -> list of lambdas. Returns per-sequence metrics for '<m> uniform', '<m> windows', '<m> fused<lam>'."""
    per = {}
    for f in sorted(Path(gt_dir).glob("*.npz")):
        seq, q0 = None, None
        for m, ls in lams.items():
            pu, pw = (Path(runs[f"{m} {k}"]) / "pred" / name / f.name for k in ("uniform", "windows"))
            if not (pu.exists() and pw.exists()):
                continue
            U, W = np.load(pu), np.load(pw)
            if seq is None:
                seq = tapvid_npz.load(str(f), T, decode_all=False)
                q0 = U["query_idx"]
                gt = seq.tracks_ref0[:, q0].astype(np.float64)
                masks, oerr = sequence_masks(gt)
            assert np.array_equal(U["query_idx"], q0) and np.array_equal(W["query_idx"], q0), (name, f.stem, m)
            Xu, Xw = U["traj"].astype(np.float64), W["traj"].astype(np.float64)
            per.setdefault(f"{m} uniform", {})[f.stem] = metrics(gt, Xu, masks, oerr)
            per.setdefault(f"{m} windows", {})[f.stem] = metrics(gt, Xw, masks, oerr)
            for lam in ls:
                per.setdefault(f"{m} fused{lam}", {})[f.stem] = metrics(gt, fuse(Xu, Xw, K_OF[m], lam), masks, oerr)
    return per


def summary(per: dict) -> dict:
    return {lab: {"n": len(d), **{k: _mean([v.get(k) for v in d.values()]) for k in KEYS}} for lab, d in per.items()}


def select(out: Path):
    res = {"valA": {}, "selected": {}}
    pers = {n: run_set(g, T, n, VAL_RUNS, {m: LAMBDAS for m in MODELS}) for n, (g, T) in VAL.items()}
    for n, p in pers.items():
        res["valA"][n] = summary(p)
    for m in MODELS:
        mean = lambda lab, k: float(np.mean([res["valA"][n][lab][k] for n in VAL]))   # noqa: E731
        base_all, base_hard = mean(f"{m} uniform", "all"), mean(f"{m} uniform", "hardK32")
        cand = {lam: (mean(f"{m} fused{lam}", "all"), mean(f"{m} fused{lam}", "hardK32")) for lam in LAMBDAS}
        adm = [lam for lam, (a, _) in cand.items() if a >= base_all - 0.005]
        best = max(adm, key=lambda lam: (round(cand[lam][1], 6), -lam)) if adm else None
        sel = best if best is not None and cand[best][1] - base_hard >= 0.005 else None
        res["selected"][m] = {"lambda": sel, "uniform_all": base_all, "uniform_hardK32": base_hard,
                              "candidates": {str(k): v for k, v in cand.items()}, "admissible": adm, "best": best}
    out.mkdir(parents=True, exist_ok=True)
    (out / "selected.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["selected"], indent=1))


def test(sel_path: Path, out: Path):
    sel = {m: v["lambda"] for m, v in json.loads(sel_path.read_text())["selected"].items() if v["lambda"] is not None}
    spec = json.loads(Path("configs/t20_spec.json").read_text())
    res = {"lambda": sel, "sets": {}}
    for name, cfg in spec.items():
        per = run_set(cfg["gt"], cfg["T"], name, cfg["runs"], {m: [lam] for m, lam in sel.items()})
        boots = {}
        for m, lam in sel.items():
            F = f"{m} fused{lam}"
            for b in ("uniform", "windows"):
                B = f"{m} {b}"
                if F not in per or B not in per:
                    continue
                common = sorted(set(per[F]) & set(per[B]))
                for k in KEYS:
                    d = [per[F][q][k] - per[B][q][k] for q in common if k in per[F][q] and k in per[B][q]]
                    boots[f"{F} - {B} / {k}"] = bootstrap(d)
        res["sets"][name] = {"T": cfg["T"], "summary": summary(per), "bootstrap": boots, "per_sequence": per}
        for p, b in boots.items():
            if p.endswith((" / all", " / hardK32", " / BI_K32")) and b and b.get("ci95"):
                print(f"{name:12s} {p:40s} {b['mean_diff']:+.4f} [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}]", flush=True)
    md = lambda s, p: (res["sets"][s]["bootstrap"].get(p) or {}).get("mean_diff")   # noqa: E731
    a, b, c = {}, {}, {}
    for m, lam in sel.items():
        F, U = f"{m} fused{lam}", f"{m} uniform"
        for s in ("po_test1000", "po_test2000"):
            x = md(s, f"{F} - {U} / hardK32")
            a[f"{m} {s}"] = {"diff": x, "holds": x is not None and x >= 0.02}
            y = md(s, f"{F} - {U} / BI_K32")
            c[f"{m} {s}"] = {"diff": y, "holds": y is not None and y >= 0.05}
        for s in spec:
            x = md(s, f"{F} - {U} / all")
            if x is not None:
                b[f"{m} {s}"] = {"diff": x, "holds": x >= -MARGIN}
    pre = {k: {"cases": v, "confirmed": bool(v) and all(e["holds"] for e in v.values())}
           for k, v in (("P-T24a", a), ("P-T24b", b), ("P-T24c", c))}
    res["preregistered"] = pre
    print(json.dumps(pre, indent=1), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "t24.json").write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=("select", "test"))
    ap.add_argument("--select", default="runs/test/T24_select/selected.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    select(Path(args.out)) if args.job == "select" else test(Path(args.select), Path(args.out))


if __name__ == "__main__":
    main()
