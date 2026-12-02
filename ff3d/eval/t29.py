"""T29 (its pre-registration): burst APD of OpenD4RT's per-target clips under four context rules, against
uniform-32's own clip ('spread'), on HOT3D-Long; reproduction gate against T28's resampled official and uniform-32.
  python -m ff3d.eval.t29 --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ff3d.data import tapvid_npz
from ff3d.eval.cluster_boot import clip_boot, cluster_boot
from ff3d.eval.t13 import sequence_masks
from ff3d.eval.t20 import keep_frames, sub_interp
from ff3d.eval.t25 import RUNS, SETS
from ff3d.eval.t28 import burst_apd
from ff3d.methods.context_clips import RULES

CTX = Path("runs/test/T29_ctx")
OTHER = ("official", "shifted", "strided")


def run_set(name, gt_dir, T):
    keep = keep_frames(T, 32)
    per = {}
    for f in sorted(Path(gt_dir).glob("*.npz")):
        paths = {r: CTX / r / "pred" / name / f.name for r in RULES}
        ref = {k: Path("runs/test") / RUNS[k] / "pred" / name / f.name for k in ("OD anchor", "OD uniform")}
        if not all(p.exists() for p in [*paths.values(), *ref.values()]):
            continue
        L = {r: np.load(p) for r, p in paths.items()}
        Rf = {k: np.load(p) for k, p in ref.items()}
        q0 = L["spread"]["query_idx"]
        assert all(np.array_equal(x["query_idx"], q0) for x in [*L.values(), *Rf.values()])
        seq = tapvid_npz.load(str(f), T, decode_all=False)
        gt = seq.tracks_ref0[:, q0].astype(np.float64)
        _, oerr = sequence_masks(gt)
        burst = np.nan_to_num(oerr[32]) >= 0.05
        every = np.ones_like(burst)
        ref_norm = np.nanmedian(np.linalg.norm(L["spread"]["frame0_pred"][0].astype(np.float64), axis=-1))
        out = {"n_burst": int((burst & np.isfinite(gt).all(-1)).sum())}
        for r in RULES:
            assert np.array_equal(L[r]["encoded_frames"], keep)
            x = L[r]["traj"].astype(np.float64)
            tk, f0 = L[r]["traj_keep"].astype(np.float64), L[r]["frame0_pred"].astype(np.float64)
            s = ref_norm / np.nanmedian(np.linalg.norm(f0, axis=-1), axis=1)          # one factor per kept frame's clip
            full = np.full((T,) + tk.shape[1:], np.nan)
            full[keep] = tk * s[:, None, None]
            xa = sub_interp(full, keep)
            out[r] = {"burst": burst_apd(gt, x, burst), "all": burst_apd(gt, x, every),
                      "burst_aligned": burst_apd(gt, xa, burst), "all_aligned": burst_apd(gt, xa, every),
                      "scale_spread": float(np.nanstd(np.log(s)))}
        out["ref_resampled_official"] = burst_apd(gt, sub_interp(Rf["OD anchor"]["traj"].astype(np.float64), keep), burst)
        out["ref_uniform"] = burst_apd(gt, Rf["OD uniform"]["traj"].astype(np.float64), burst)
        per[f.stem] = out
    return per


def diffs(per, a, b, key):
    return {c: (v[a][key] - v[b][key]) if (isinstance(v[a], dict) and v[a][key] is not None and v[b][key] is not None) else None
            for c, v in per.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    res = {}
    for name, (g, T) in SETS.items():
        per = run_set(name, g, T)
        S = {"n_clips": len(per)}
        for key in ("burst", "all", "burst_aligned", "all_aligned"):
            for r in OTHER:
                d = diffs(per, r, "spread", key)
                S[f"{r} - spread / {key}"] = {"clip": clip_boot(d), "recording": cluster_boot(d)}
        rr = [c for c, v in per.items() if v["official"]["burst"] is not None and v["ref_resampled_official"] is not None]
        S["gate"] = {
            "official_vs_T28_resampled": float(np.mean([per[c]["official"]["burst"] - per[c]["ref_resampled_official"] for c in rr])),
            "spread_vs_uniform32": float(np.mean([per[c]["spread"]["burst"] - per[c]["ref_uniform"] for c in rr])),
            "n": len(rr)}
        S["gate"]["holds"] = abs(S["gate"]["official_vs_T28_resampled"]) <= 0.002 and abs(S["gate"]["spread_vs_uniform32"]) <= 0.002
        S["means"] = {r: {k: float(np.mean([v[r][k] for v in per.values() if v[r][k] is not None]))
                          for k in ("burst", "all", "burst_aligned", "all_aligned")} for r in RULES}
        res[name] = {"summary": S, "per_clip": per}
        print(name, json.dumps({k: v for k, v in S.items() if k in ("n_clips", "gate", "means")}), flush=True)
        for k, v in S.items():
            if " - " in k:
                c = v["clip"]
                print(f"  {k:32s} {c['mean_diff']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] wins {c['wins']}"
                      f" | rec [{v['recording']['ci95'][0]:+.4f}, {v['recording']['ci95'][1]:+.4f}]", flush=True)
    S = res["hot3d1000"]["summary"]
    m = lambda r: S[f"{r} - spread / burst"]["clip"]["mean_diff"]   # noqa: E731
    A = m("official")
    res["preregistered"] = {
        "A": A,
        "P-T29a": {"shifted_minus_spread": m("shifted"), "half_A": 0.5 * A, "confirmed": m("shifted") <= 0.5 * A},
        "P-T29b": {"strided_minus_spread": m("strided"), "half_A": 0.5 * A, "confirmed": m("strided") >= 0.5 * A},
        "gate": S["gate"]}
    print(json.dumps(res["preregistered"]), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "t29.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
