"""T08: select and render the ADT-long sequences in the pre-registered order (its pre-registration, amendment of
2026-10-12), one sequence at a time:
  1. skip if a concurrent recording of the same session (name without the device suffix) is already selected;
  2. fetch main_groundtruth only; skip if the ground truth covers < 70 s (aria_trajectory.csv, first to last timestamp);
  3. fetch the other data types, render the first 2000 valid frames (stream 214-1) into a cache, delete the raw files; skip if fewer than 2000 valid frames;
until 20 sequences are selected. Every decision is appended to <out>/selection.jsonl; re-running resumes.
  envs/adt/.venv/bin/python scripts/data/adt_long_select.py --out runs/<run> [--n 20]
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
FRAMES, MIN_SEC = 2000, 70.0


def gt_seconds(seq_dir: Path) -> float:
    with open(seq_dir / "aria_trajectory.csv") as f:
        r = csv.reader(f)
        head = next(r)
        col = next(i for i, h in enumerate(head) if "timestamp" in h)
        unit = 1e-6 if head[col].endswith("_us") else 1e-9 if head[col].endswith("_ns") else None
        if unit is None:
            sys.exit(f"unknown timestamp unit in column {head[col]}")
        ts = [int(row[col]) for row in r if row]
    return (max(ts) - min(ts)) * unit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--cache-dir", default=str(ROOT / "data/adt/long_cache"))
    args = ap.parse_args()
    order = json.loads((ROOT / "secrets/adt_t08_links.json").read_text())["order"]
    raw, cache = ROOT / "data/raw/adt", Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    log = Path(args.out) / "selection.jsonl"
    done = {}
    if log.exists():
        for line in log.read_text().splitlines():
            d = json.loads(line)
            done[d["seq"]] = d

    def record(d):
        done[d["seq"]] = d
        with open(log, "a") as f:
            f.write(json.dumps(d) + "\n")
        print(json.dumps(d), flush=True)

    for rank, s in enumerate(order):
        selected = [d["seq"] for d in done.values() if d["decision"] == "selected"]
        if len(selected) >= args.n:
            break
        if s in done:
            continue
        session = s.rsplit("_", 1)[0]
        if any(x.rsplit("_", 1)[0] == session for x in selected):
            record({"seq": s, "rank": rank, "decision": "skip_concurrent"})
            continue
        subprocess.run([PY, str(ROOT / "scripts/data/adt_fetch.py"), "--sequences", s, "--types", "main_groundtruth"], check=True)
        sec = gt_seconds(raw / s)
        if sec < MIN_SEC:
            shutil.rmtree(raw / s, ignore_errors=True)
            record({"seq": s, "rank": rank, "decision": "skip_gt_short", "gt_seconds": round(sec, 2)})
            continue
        subprocess.run([PY, str(ROOT / "scripts/data/adt_fetch.py"), "--sequences", s], check=True)
        c = cache / f"{s}.npz"
        r = subprocess.run([PY, str(ROOT / "scripts/data/make_adt_long.py"), "render", "--seq-dir", str(raw / s),
                            "--out", str(c), "--frames", str(FRAMES)], check=True, capture_output=True, text=True)
        info = [json.loads(l) for l in r.stdout.splitlines() if l.startswith("{")]
        shutil.rmtree(raw / s, ignore_errors=True)
        shutil.rmtree(raw / "_incoming" / s, ignore_errors=True)
        if not c.exists():
            record({"seq": s, "rank": rank, "decision": "skip_frames", "gt_seconds": round(sec, 2), "render": info})
            continue
        record({"seq": s, "rank": rank, "decision": "selected", "gt_seconds": round(sec, 2), "render": info})
    sel = [d["seq"] for d in done.values() if d["decision"] == "selected"]
    print(json.dumps({"selected": len(sel), "sequences": sel}), flush=True)
    if len(sel) < args.n:
        sys.exit(f"only {len(sel)} sequences selected from the {len(order)} candidates in the links file")


if __name__ == "__main__":
    main()
