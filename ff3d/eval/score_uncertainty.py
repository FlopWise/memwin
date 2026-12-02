"""E02 evaluation: visibility-state prediction and 3D-error uncertainty on dumped (track, frame) rows.

Methods compared on the same rows:
  head      learned head (ff3d.methods.vis_unc_head), trained on PO-train
  raw_c3d   backbone's warp3d confidence; log σ = a·c3d + b fitted on a calibration split (PO-val)
  heur      log σ = linear(dt, border_proj, inside_proj) fitted on the calibration split
  const     one constant σ fitted on the calibration split (sanity floor)
Visibility baselines: best single raw feature (AUROC computed in its better direction, which favours it).
Metrics: AUROC(visible vs not), AUROC(in-image vs out), 3-way accuracy (head only), Laplace NLL, 90% coverage,
AUSE (area between the sparsification curve and the oracle curve; errors normalised by GT median depth).
Usage: python -m ff3d.eval.score_uncertainty --rows 'data/e02/val_T1000_mem8/*.npz' --calib 'data/e02/val_T500_mem8/*.npz' \
           --head <dir>/head.pt --out <json>
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from ff3d.methods.vis_unc_head import LN10, load_head, load_rows, predict


def auroc(score, pos):
    r = np.empty(len(score))
    r[np.argsort(score, kind="stable")] = np.arange(len(score))
    n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].mean() - (n1 - 1) / 2) / n0) if n1 and n0 else float("nan")


def ause(sigma, err, n=50):
    order_pred, order_orc = np.argsort(-sigma), np.argsort(-err)
    fr = np.linspace(0, 0.98, n)
    cp, co = [], []
    for f in fr:
        k = int(f * len(err))
        cp.append(err[order_pred[k:]].mean())
        co.append(err[order_orc[k:]].mean())
    cp, co = np.array(cp), np.array(co)
    return float(np.trapezoid(cp - co, fr)), cp.tolist(), co.tolist()


def unc_metrics(log_sigma, err):
    s = np.exp(log_sigma)
    a, _, _ = ause(s, err)
    return {"NLL": float(np.mean(log_sigma + err / s)), "cov90": float(np.mean(err <= s * LN10)), "AUSE": a,
            "n": int(len(err))}


def fit_linear_logsigma(Xc, ec):
    """Fit log σ = Xc·w + b by minimising Laplace NLL (convex in (w, b))."""
    import torch
    X = torch.from_numpy(np.c_[Xc, np.ones(len(Xc))]).double()
    e = torch.from_numpy(ec).double()
    w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        ls = X @ w
        loss = (ls + e / ls.exp()).mean()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True, help="dump files to evaluate")
    ap.add_argument("--calib", required=True, help="dump files used only to fit the baselines' calibration (PO-val)")
    ap.add_argument("--head", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    first = sorted(glob.glob(args.rows))[0]
    names = json.loads((Path(first).parent / "FEAT_NAMES.json").read_text())
    has_ens = "ens_spread" in np.load(first).files
    if has_ens:
        X, S, E, _, SP = load_rows(args.rows, extra="ens_spread")
        Xc, Sc, Ec, _, SPc = load_rows(args.calib, per_clip=200_000, seed=2, extra="ens_spread")
    else:
        X, S, E, _ = load_rows(args.rows)
        Xc, Sc, Ec, _ = load_rows(args.calib, per_clip=200_000, seed=2)
    j = {n: i for i, n in enumerate(names)}
    res = {"n_rows": int(len(X)), "state_frac": (np.bincount(S, minlength=3) / len(S)).tolist()}

    model, mu, sd = load_head(args.head)
    P, LS = predict(model, mu, sd, X)
    vis = S == 0
    res["visibility"] = {
        "head_AUROC_visible": auroc(P[:, 0], vis),
        "head_AUROC_inimage": auroc(P[:, 0] + P[:, 1], S < 2),
        "head_acc3": float((P.argmax(1) == S).mean()),
        "best_raw_AUROC_visible": max((max(auroc(X[:, i], vis), 1 - auroc(X[:, i], vis)), n) for n, i in j.items()),
        "best_raw_AUROC_inimage": max((max(auroc(X[:, i], S < 2), 1 - auroc(X[:, i], S < 2)), n) for n, i in j.items()),
    }
    w_raw = fit_linear_logsigma(Xc[:, [j["c3d"]]], Ec)
    w_heu = fit_linear_logsigma(Xc[:, [j["dt"], j["border_proj"], j["inside_proj"]]], Ec)
    w_con = fit_linear_logsigma(np.zeros((len(Xc), 0)), Ec)
    cands = {
        "head": LS,
        "raw_c3d": np.c_[X[:, [j["c3d"]]], np.ones(len(X))] @ w_raw,
        "heur": np.c_[X[:, [j["dt"], j["border_proj"], j["inside_proj"]]], np.ones(len(X))] @ w_heu,
        "const": np.full(len(X), w_con[0]),
    }
    if has_ens:  # B3: test-time ensemble spread (block boundaries shifted by L/2), calibrated on the calib split
        w_ens = fit_linear_logsigma(np.log(SPc + 1e-4)[:, None], Ec)
        cands["ensemble"] = np.c_[np.log(SP + 1e-4), np.ones(len(X))] @ w_ens
    res["uncertainty"] = {}
    for name, ls in cands.items():
        res["uncertainty"][name] = {"all": unc_metrics(ls, E)}
        for st, sname in enumerate(["visible", "occluded", "out_of_frame"]):
            m = S == st
            if m.any():
                res["uncertainty"][name][sname] = unc_metrics(ls[m], E[m])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({"visibility": res["visibility"],
                      "uncertainty_all": {k: v["all"] for k, v in res["uncertainty"].items()}}, indent=1))


if __name__ == "__main__":
    main()
