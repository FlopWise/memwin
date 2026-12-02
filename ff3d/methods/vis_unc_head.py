"""E02 head: per-(track, frame) visibility state (visible / occluded / out-of-frame) + Laplace scale of the 3D error.

Inputs are the frozen backbone's own output features (ff3d.methods.reanchor.FEAT_NAMES) dumped by
ff3d.methods.dump_features. Trained on PointOdyssey-train dumps only; model selection on PO-val.
Usage:
  python -m ff3d.methods.vis_unc_head train --train 'data/e02/train_*/*.npz' --val 'data/e02/val_T1000_mem8/*.npz' --out <dir>
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ff3d.utils.runctl import check_pause

LN10 = float(np.log(10.0))  # |e| ~ Exp(1/σ) for Laplace e, so P(|e| ≤ σ ln 10) = 0.9


def load_rows(pattern: str, per_clip: int | None = None, seed: int = 0, extra: str | None = None):
    """Stack (features, state, err) rows from dump files; optionally subsample per clip (training).
    With `extra` (e.g. "ens_spread"), also return that per-(t, i) array aligned with the rows."""
    rng = np.random.default_rng(seed)
    X, S, E, clip, XT = [], [], [], [], []
    for i, f in enumerate(sorted(glob.glob(pattern))):
        d = np.load(f)
        x = d["feats"].astype(np.float32).reshape(-1, d["feats"].shape[-1])
        s = d["state"].reshape(-1).astype(np.int64)
        e = d["err"].reshape(-1).astype(np.float32)
        xt = d[extra].reshape(-1).astype(np.float32) if extra else np.zeros(len(e), np.float32)
        ok = np.isfinite(x).all(1) & np.isfinite(e) & np.isfinite(xt)
        x, s, e, xt = x[ok], s[ok], e[ok], xt[ok]
        if per_clip is not None and len(x) > per_clip:
            k = rng.choice(len(x), per_clip, replace=False)
            x, s, e, xt = x[k], s[k], e[k], xt[k]
        X.append(x), S.append(s), E.append(e), clip.append(np.full(len(x), i)), XT.append(xt)
    out = (np.concatenate(X), np.concatenate(S), np.concatenate(E), np.concatenate(clip))
    return out + (np.concatenate(XT),) if extra else out


class Head(nn.Module):
    """depth = 0 gives a linear model (logistic regression + log-linear σ)."""

    def __init__(self, d_in: int, width: int = 256, depth: int = 3, dropout: float = 0.0):
        super().__init__()
        layers, d = [], d_in
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.GELU(), nn.Dropout(dropout)]
            d = width
        self.body = nn.Sequential(*layers)
        self.out = nn.Linear(d, 4)  # 3 state logits + log sigma

    def forward(self, x):
        y = self.out(self.body(x))
        return y[:, :3], y[:, 3]


def laplace_nll(log_sigma, err):
    """NLL of |e| under e ~ Laplace(0, σ): |e| ~ Exponential with mean σ."""
    return log_sigma + err / log_sigma.exp()


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    Xtr, Str, Etr, _ = load_rows(args.train, per_clip=args.per_clip, seed=args.seed)
    Xva, Sva, Eva, _ = load_rows(args.val, per_clip=200_000, seed=1)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    to = lambda a: torch.from_numpy(a).to(dev)
    xtr, str_, etr = to((Xtr - mu) / sd), to(Str), to(Etr)
    xva, sva, eva = to((Xva - mu) / sd), to(Sva), to(Eva)
    w = torch.tensor(len(Str) / (3 * np.bincount(Str, minlength=3) + 1), dtype=torch.float32, device=dev)
    model = Head(xtr.shape[1], args.width, args.depth, args.dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * (len(xtr) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    last = out / "ckpt_last.pt"
    log, best, start = [], (np.inf, None, -1), 0
    if last.exists():  # resume: model / optimiser / scheduler / RNG state of the last finished epoch
        ck = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]), opt.load_state_dict(ck["opt"]), sched.load_state_dict(ck["sched"])
        torch.set_rng_state(ck["rng_cpu"])
        if dev == "cuda":
            torch.cuda.set_rng_state(ck["rng_cuda"])
        log, best, start = ck["log"], ck["best"], ck["epoch"] + 1
        print(f"resumed from epoch {ck['epoch']}", flush=True)
    for ep in range(start, args.epochs):
        model.train()
        perm = torch.randperm(len(xtr), device=dev)
        for i in range(0, len(perm) - args.batch + 1, args.batch):
            b = perm[i:i + args.batch]
            logits, ls = model(xtr[b])
            loss = F.cross_entropy(logits, str_[b], weight=w) + laplace_nll(ls, etr[b]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            logits, ls = model(xva)
            ce = F.cross_entropy(logits, sva).item()
            nll = laplace_nll(ls, eva).mean().item()
        log.append({"epoch": ep, "val_ce": ce, "val_nll": nll, "train_loss_last": loss.item()})
        print(json.dumps(log[-1]), flush=True)
        if ce + nll < best[0]:
            best = (ce + nll, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ep)
        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep,
              "log": log, "best": best, "rng_cpu": torch.get_rng_state(),
              "rng_cuda": torch.cuda.get_rng_state() if dev == "cuda" else None}
        torch.save(ck, out / "ckpt_last.tmp.pt")
        (out / "ckpt_last.tmp.pt").replace(last)
        if ep < args.epochs - 1:
            check_pause(f"after epoch {ep}")
    torch.save({"state_dict": best[1], "mu": mu, "sd": sd, "args": vars(args), "best_epoch": best[2],
                "n_train": int(len(Xtr))}, out / "head.pt")
    (out / "train_log.json").write_text(json.dumps(log, indent=1))
    print("saved", out / "head.pt", "best epoch", best[2])


def load_head(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    a = ck["args"]
    m = Head(len(ck["mu"]), a["width"], a["depth"], a.get("dropout", 0.0)).to(device)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, ck["mu"], ck["sd"]


@torch.no_grad()
def predict(model, mu, sd, X, device="cpu", batch=1_000_000):
    P, LS = [], []
    for i in range(0, len(X), batch):
        logits, ls = model(torch.from_numpy((X[i:i + batch] - mu) / sd).to(device))
        P.append(logits.softmax(-1).cpu().numpy())
        LS.append(ls.cpu().numpy())
    return np.concatenate(P), np.concatenate(LS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--train", required=True)
    t.add_argument("--val", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--per-clip", type=int, default=100_000)
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--batch", type=int, default=8192)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--width", type=int, default=256)
    t.add_argument("--depth", type=int, default=3)
    t.add_argument("--dropout", type=float, default=0.0)
    t.add_argument("--wd", type=float, default=1e-4)
    t.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    train(args)
