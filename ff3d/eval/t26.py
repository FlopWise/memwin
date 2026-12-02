"""T26 (its pre-registration): uniform-K plus the windows' residual only on flagged track segments.

  select: per model, tau and lambda on PO-valA-500 / -1000 -> <out>/selected.json
  test:   the selected values on the sets of configs/t26_spec.json -> <out>/t26.json
  python -m ff3d.eval.t26 select --spec configs/t26_spec.json --out runs/test/T26_select
  python -m ff3d.eval.t26 test --spec configs/t26_spec.json --select runs/test/T26_select/selected.json --out <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ff3d.data import tapvid_npz
from ff3d.eval.hard_tracks import bootstrap
from ff3d.eval.t13 import _mean, sequence_masks
from ff3d.eval.t20 import K_OF, keep_frames, sub_interp
from ff3d.eval.t24 import metrics as _metrics
from ff3d.metrics.track3d import THRESHOLDS_M, median_scale

MODELS = ("UQ", "OD", "4RC")
BLOCK = {"UQ": 32, "OD": 23, "4RC": 16}
LAMS = (0.5, 1.0)
GRID = [(t, l, None) for t in (0.0025, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32) for l in LAMS] + \
       [(t, l, q) for t in (0.02, 0.04, 0.08, 0.16) for l in LAMS for q in (0.25, 0.5)]   # A2: larger tau, block budget q
KEYS = ("all", "dyn", "strong", "slide2cm", "hardK32", "burst", "BI_K32", "Survival", "all_EPE", "share", "flag")
VAL = ("valA500", "valA1000")


def metrics(gt, pred, masks, oerr):
    """T24's metrics plus APD on the burst point-frames (32-frame interpolation error >= 5 cm; T25 amendment A1)."""
    r = _metrics(gt, pred, masks, oerr)
    valid = np.isfinite(gt).all(-1) & np.isfinite(pred).all(-1)
    sc = median_scale(np.nan_to_num(pred), np.nan_to_num(gt), valid)
    err = np.linalg.norm(sc * np.nan_to_num(pred) - np.nan_to_num(gt), axis=-1)
    b = valid & (np.nan_to_num(oerr[32]) >= 0.05)
    if b.sum() >= 100:
        r["burst"] = float(np.mean([(err[b] < t).mean() for t in THRESHOLDS_M]))
    return r


def self_error(Xu: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """(K, N): e_ik at encoded frames, 0 at both ends; scale-free."""
    s = float(np.nanmedian(np.linalg.norm(Xu, axis=-1)))
    Xk = Xu[keep]
    w = ((keep[1:-1] - keep[:-2]) / (keep[2:] - keep[:-2]))[:, None, None]
    e = np.zeros(Xk.shape[:2])
    e[1:-1] = np.linalg.norm(Xk[1:-1] - ((1 - w) * Xk[:-2] + w * Xk[2:]), axis=-1) / max(s, 1e-9)
    return np.nan_to_num(e)


def gate(Xu: np.ndarray, keep: np.ndarray, tau: float, L: int, q: float | None = None):
    """mask (T, N) of flagged segments, and the share of windows blocks holding one. q: only the top share q of the
    blocks (ranked by flagged point-frames) run; flags elsewhere are dropped (amendment A2)."""
    e = self_error(Xu, keep)
    flag = np.maximum(e[:-1], e[1:]) >= tau                                # (K-1, N)
    T = len(Xu)
    seg = np.clip(np.searchsorted(keep, np.arange(T), side="right") - 1, 0, len(keep) - 2)
    mask = flag[seg]
    blocks = np.arange(T) // L
    nb = blocks.max() + 1
    cnt = np.array([mask[blocks == b].sum() for b in range(nb)])
    if q is not None:
        run = np.zeros(nb, bool)
        run[np.argsort(-cnt, kind="stable")[:int(np.ceil(q * nb))]] = True
        run &= cnt > 0
        mask = mask & run[blocks][:, None]
    return mask, float(np.mean([mask[blocks == b].any() for b in range(nb)])), float(mask.mean())


def fuse(Xu, Xw, keep, mask, lam):
    ok = np.isfinite(Xu).all(-1) & np.isfinite(Xw).all(-1)
    nu, nw = np.linalg.norm(Xu[ok], axis=-1), np.linalg.norm(Xw[ok], axis=-1)
    s = float(np.median(nu[nw > 0] / nw[nw > 0]))
    R = s * Xw - sub_interp(s * Xw, keep)
    return Xu + lam * np.where(np.isfinite(R) & mask[..., None], R, 0.0)


def auroc(score, label):
    from scipy.stats import rankdata
    n1, n0 = int(label.sum()), int((~label).sum())
    if not n1 or not n0:
        return None
    r = rankdata(score)
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def run_set(name, cfg, grids):
    """grids: model -> list of (tau, lam)."""
    per, aucs = {}, {m: [] for m in grids}
    for f in sorted(Path(cfg["gt"]).glob("*.npz")):
        seq = None
        for m, gs in grids.items():
            pu, pw = (Path(cfg["runs"][f"{m} {k}"]) / "pred" / name / f.name for k in ("uniform", "windows"))
            if not (pu.exists() and pw.exists()):
                continue
            U, W = np.load(pu), np.load(pw)
            if seq is None:
                seq = tapvid_npz.load(str(f), cfg["T"], decode_all=False)
                q0 = U["query_idx"]
                gt = seq.tracks_ref0[:, q0].astype(np.float64)
                masks, oerr = sequence_masks(gt)
            assert np.array_equal(U["query_idx"], q0) and np.array_equal(W["query_idx"], q0), (name, f.stem, m)
            Xu, Xw = U["traj"].astype(np.float64), W["traj"].astype(np.float64)
            keep = keep_frames(len(Xu), K_OF[m])
            per.setdefault(f"{m} uniform", {})[f.stem] = metrics(gt, Xu, masks, oerr)
            per.setdefault(f"{m} windows", {})[f.stem] = metrics(gt, Xw, masks, oerr)
            a = auroc(self_error(Xu, keep).max(0), masks["strong"] if name.startswith("hot3d") else masks["hardK32"])
            if a is not None:
                aucs[m].append(a)
            for tau, lam, q in gs:
                mask, share, fl = gate(Xu, keep, tau, BLOCK[m], q)
                r = metrics(gt, fuse(Xu, Xw, keep, mask, lam), masks, oerr)
                r["share"], r["flag"] = share, fl
                per.setdefault(f"{m} gated{tau}_{lam}_{q}", {})[f.stem] = r
    return per, {m: (float(np.mean(v)) if v else None) for m, v in aucs.items()}


def summary(per):
    return {lab: {"n": len(d), **{k: _mean([v.get(k) for v in d.values()]) for k in KEYS}} for lab, d in per.items()}


def select(spec, out, models=MODELS):
    res = {"valA": {}, "selected": {}, "auroc": {}}
    grid = GRID
    for n in VAL:
        per, res["auroc"][n] = run_set(n, spec[n], {m: grid for m in models})
        res["valA"][n] = summary(per)
    mean = lambda lab, k: float(np.mean([res["valA"][n][lab][k] for n in VAL]))  # noqa: E731
    for m in models:
        ba, bb = mean(f"{m} uniform", "all"), mean(f"{m} uniform", "BI_K32")
        cand = {g: tuple(mean(f"{m} gated{g[0]}_{g[1]}_{g[2]}", k) for k in ("all", "BI_K32", "share")) for g in grid}
        adm = [g for g, v in cand.items() if v[0] >= ba - 0.002 and v[2] <= 0.5]
        best = max(adm, key=lambda g: (round(cand[g][1], 6), g[0])) if adm else None  # ties: larger tau
        ok = best is not None and cand[best][1] - bb >= 0.02
        res["selected"][m] = {"tau": best[0] if ok else None, "lambda": best[1] if ok else None, "q": best[2] if ok else None, "best": best, "uniform_all": ba, "uniform_BI": bb,
                              "windows_BI": mean(f"{m} windows", "BI_K32"), "windows_all": mean(f"{m} windows", "all"),
                              "candidates": {f"{g[0]}_{g[1]}_{g[2]}": v for g, v in cand.items()}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "selected.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"auroc": res["auroc"], "selected": {m: {k: v[k] for k in v if k != "candidates"} for m, v in res["selected"].items()}}, indent=1))


def test(spec, sel_path, out):
    sel = {m: (v["tau"], v["lambda"], v["q"]) for m, v in json.loads(sel_path.read_text())["selected"].items() if v["tau"] is not None}
    res = {"selected": sel, "sets": {}}
    for name, cfg in spec.items():
        if name in VAL:
            continue
        per, au = run_set(name, cfg, {m: [g] for m, g in sel.items()})
        if not per:
            continue
        boots = {}
        for m, (t, l, q) in sel.items():
            F = f"{m} gated{t}_{l}_{q}"
            for b in ("uniform", "windows"):
                B = f"{m} {b}"
                if F in per and B in per:
                    common = sorted(set(per[F]) & set(per[B]))
                    for k in ("all", "strong", "slide2cm", "hardK32", "burst", "BI_K32", "Survival", "all_EPE"):
                        d = [per[F][q][k] - per[B][q][k] for q in common if k in per[F][q] and k in per[B][q]]
                        boots[f"{F} - {B} / {k}"] = bootstrap(d)
        res["sets"][name] = {"T": cfg["T"], "summary": summary(per), "auroc": au, "bootstrap": boots, "per_sequence": per}
        print(name, json.dumps(summary(per), indent=0)[:1500], flush=True)
    S = res["sets"]
    val = lambda s, lab, k: (S[s]["summary"].get(lab) or {}).get(k) if s in S else None  # noqa: E731
    a, b, c, d = {}, {}, {}, {}
    for m, (t, l, q) in sel.items():
        G, U, W = f"{m} gated{t}_{l}_{q}", f"{m} uniform", f"{m} windows"
        for s in S:
            if val(s, G, "all") is None:
                continue
            x = val(s, G, "all") - val(s, U, "all")
            a[f"{m} {s}"] = {"diff": x, "holds": x >= -0.005}
            y = val(s, G, "share")
            c[f"{m} {s}"] = {"share": y, "holds": y <= 0.5}
        for s in ("hot3d1000", "po_test1000", "po_test2000"):
            if val(s, G, "BI_K32") is None:
                continue
            g, w = val(s, G, "BI_K32") - val(s, U, "BI_K32"), val(s, W, "BI_K32") - val(s, U, "BI_K32")
            b[f"{m} {s}"] = {"gain": g, "windows_gain": w, "holds": g >= 0.5 * w}
        if val("hot3d1000", G, "burst") is not None:
            x = val("hot3d1000", G, "burst") - val("hot3d1000", U, "burst")
            d[m] = {"diff": x, "holds": x >= 0.01}
    res["preregistered"] = {k: {"cases": v, "confirmed": bool(v) and all(e["holds"] for e in v.values())}
                            for k, v in (("P-T26a", a), ("P-T26b", b), ("P-T26c", c), ("P-T26d", d))}
    print(json.dumps(res["preregistered"], indent=1), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "t26.json").write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=("select", "test"))
    ap.add_argument("--spec", default="configs/t26_spec.json")
    ap.add_argument("--select", default="runs/test/T26_select/selected.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    a = ap.parse_args()
    spec = json.loads(Path(a.spec).read_text())
    select(spec, Path(a.out), tuple(a.models)) if a.job == "select" else test(spec, Path(a.select), Path(a.out))


if __name__ == "__main__":
    main()
