"""Write results/main_table.json: the rows of the main table, read from the logged metrics in results/runs/test.

Uses the run definitions and the summary reader of ff3d.eval.paper_tables (the same definitions that produce the
LaTeX table), so the JSON and the paper table cannot disagree. Nothing is copied by hand.

  python scripts/make_results.py            # reads results/runs/test, writes results/main_table.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ff3d.eval import paper_tables as pt  # noqa: E402


# HOT3D-Long-style test sets (HOT3D-Clips, 500 and 1000 frames). Only the official mode and MemWin of OpenD4RT and
# Point4D are exported here, the pairs behind the claim on the project page; other HOT3D runs stay in results/runs/test.
HOT3D = [("hot3d500", "HOT3D-500"), ("hot3d1000", "HOT3D-1000")]
HOT3D_RUNS = {
    ("OD", "Anchor clip (official)"): {"hot3d500": "R5_od/anchor", "hot3d1000": "R5_od/anchor"},
    ("OD", "Memory windows"): {"hot3d500": "R5_od/windows", "hot3d1000": "R5_od/windows"},
    ("P4D", "Chunk-and-chain (official)"): {"hot3d500": "R5_p4d/official", "hot3d1000": "R5_p4d/official"},
    ("P4D", "Memory windows"): {"hot3d500": "T32_test_1/memwin", "hot3d1000": "T32_test_2/memwin"},
}


def clean(label: str) -> str:
    """LaTeX markup of the paper tables -> plain text for the JSON and the page."""
    return label.replace("$^\\star$", "*").replace("$^\\dagger$", "†")


def build(root: Path) -> dict:
    pt.R = root
    p4d = [i for i, x in enumerate(pt.STRATS) if x[1] == "P4D"][0]
    t32 = pt.STRATS_T32 if (root / pt.T32_RUNS["po_test1000"] / "metrics_po_test1000.json").exists() else []
    order = pt.STRATS[:p4d] + pt.STRATS_4RC + pt.STRATS[p4d:p4d + 1] + t32 + pt.STRATS[p4d + 1:]
    rows = []
    for name, model, special, default in order:
        apd, status = {}, {}
        for key, _ in pt.SETS_MAIN:
            run = special.get(key, default)
            if run == "n/r":
                apd[key], status[key] = None, "not_run_memory"
                continue
            m = pt.summary(run, key) if run else None
            apd[key] = None if m is None else round(float(m["APD"]), 4)
            status[key] = ("oom" if run is None and name == "Whole clip" else "not_run" if m is None else "ok")
        t = pt.summary(special.get("po_test1000", default) or "", "po_test1000") if (
            special.get("po_test1000", default)) else None
        for key, _ in HOT3D:
            run = HOT3D_RUNS.get((model, name), {}).get(key)
            m = pt.summary(run, key) if run else None
            apd[key] = None if m is None else round(float(m["APD"]), 4)
            status[key] = "ok" if m is not None else "not_exported"
        rows.append({
            "model": model,
            "strategy": clean(pt.DISP.get(name, name)),
            "memwin": name == "Memory windows",
            "online": name.startswith(("Memory", "Anchor", "Chunk")),
            "apd": apd,
            "status": status,
            "po1000_seconds": None if t is None else round(float(t["mean_seconds"]), 1),
            "po1000_peak_gib": None if t is None else round(float(t["max_peak_mem_gb"]), 1),
        })
    sets = [{"key": k, "label": clean(lab)} for k, lab in pt.SETS_MAIN]
    sets += [{"key": k, "label": lab} for k, lab in HOT3D]
    # official mode vs MemWin for the same model on every test set (the pairs behind the project page's claim)
    pairs = []
    for model, official in (("OD", "Anchor clip (official)"), ("P4D", "Chunk-and-chain (official)")):
        off = next(r for r in rows if r["model"] == model and r["strategy"] == official)
        mw = next(r for r in rows if r["model"] == model and r["memwin"])
        for sk in sets:
            a, b = off["apd"][sk["key"]], mw["apd"][sk["key"]]
            if a is not None and b is not None:
                pairs.append({"model": model, "set": sk["label"], "official": a, "memwin": b, "gain": round(b - a, 4)})
    gains = [x["gain"] for x in pairs]
    summary = {"pairs": len(pairs), "memwin_higher": sum(g > 0 for g in gains),
               "max_gain": max(gains), "min_gain": min(gains),
               "lower_pairs": [f"{x['model']} {x['set']}" for x in pairs if x["gain"] <= 0]}
    return {"sets": sets, "rows": rows, "pairs": pairs, "pair_summary": summary,
            "source": "results/runs/test (logged metrics_<set>.json); definitions in ff3d/eval/paper_tables.py"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "results" / "runs" / "test"))
    ap.add_argument("--out", default=str(ROOT / "results" / "main_table.json"))
    args = ap.parse_args()
    data = build(Path(args.root))
    Path(args.out).write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {args.out}: {len(data['rows'])} rows, {len(data['sets'])} test sets")


if __name__ == "__main__":
    main()
