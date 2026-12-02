"""T08: download ADT files on the cluster from secrets/adt_t08_links.json and unpack them with adt_unpack.py (which
mirrors projectaria_tools' dataset downloader: sha1 check, zips extracted into <out>/<sequence>/, main VRS renamed).
Signed URLs go to curl on stdin (`-K -`), never on a command line (process lists are visible to other users).
Files are fetched one at a time with 8 parallel byte ranges; sha1 is checked against the CDN file before unpacking.

  envs/adt/.venv/bin/python scripts/data/adt_fetch.py --sequences SEQ [SEQ ...] [--types main_groundtruth]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TYPES = ["main_vrs", "main_groundtruth", "segmentation", "depth"]   # TAPVid-3D's data types (T08)


def sha1(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def curl_to(url: str, f, byte_range: str | None = None) -> int:
    """curl into an open binary file; the URL is passed on stdin."""
    args = ["curl", "-fsSL", "-K", "-"] + (["-r", byte_range] if byte_range else [])
    return subprocess.run(args, input=f'url = "{url}"\n'.encode(), stdout=f).returncode


def fetch(url: str, size: int, dst: Path, n: int = 8) -> None:
    """n parallel byte ranges (resumable part files), then concatenated."""
    part = -(-size // n)

    def get(i):
        a, b = i * part, min((i + 1) * part, size) - 1
        p = dst.with_name(dst.name + f".p{i}")
        have = p.stat().st_size if p.exists() else 0
        if a + have <= b:
            with open(p, "ab") as f:
                if curl_to(url, f, f"{a + have}-{b}"):
                    raise RuntimeError(f"range {i} failed")
        return p

    for attempt in range(5):
        try:
            with ThreadPoolExecutor(n) as ex:
                parts = list(ex.map(get, range(n)))
            break
        except RuntimeError as e:
            print(f"retry {attempt}: {e}", flush=True)
            time.sleep(10)
    else:
        sys.exit(f"failed: {dst}")
    with open(dst, "wb") as out:
        for p in parts:
            with open(p, "rb") as f:
                while chunk := f.read(1 << 24):
                    out.write(chunk)
            p.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--links", default=str(ROOT / "secrets/adt_t08_links.json"))
    ap.add_argument("--sequences", nargs="+", required=True)
    ap.add_argument("--types", nargs="+", default=TYPES)
    ap.add_argument("--raw", default=str(ROOT / "data/raw/adt"))
    args = ap.parse_args()
    cdn = json.loads(Path(args.links).read_text())
    seqs = cdn["sequences"]
    inc = Path(args.raw) / "_incoming"
    inc.mkdir(parents=True, exist_ok=True)
    manifest = {"sequence_config": cdn["sequence_config"], "sequences": {}}
    for s in args.sequences:
        manifest["sequences"][s] = {t: {k: seqs[s][t][k] for k in ("filename", "sha1sum")}
                                    for t in args.types if t in seqs[s] and seqs[s][t].get("download_url")}
    (inc / f"manifest_{int(time.time() * 1000)}.json").write_text(json.dumps(manifest, indent=1))
    for s in args.sequences:
        for t, meta in manifest["sequences"][s].items():
            if (Path(args.raw) / s / "_unpacked.json").exists() and json.loads(
                    (Path(args.raw) / s / "_unpacked.json").read_text()).get(t):
                continue
            dst = inc / s / f"{t}__{meta['filename']}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            if not (dst.exists() and sha1(dst) == meta["sha1sum"]):
                size = int(seqs[s][t].get("file_size_bytes") or 0)
                if size > 256 << 20:
                    fetch(seqs[s][t]["download_url"], size, dst)
                else:
                    with open(dst, "wb") as f:
                        if curl_to(seqs[s][t]["download_url"], f):
                            sys.exit(f"download failed: {s} {t}")
            got = sha1(dst)
            if got != meta["sha1sum"]:
                dst.unlink()
                sys.exit(f"sha1 mismatch for {s} {t}")
            print(json.dumps({"seq": s, "type": t, "MB": round(dst.stat().st_size / 1e6, 1),
                              "sec": round(time.time() - t0, 1)}), flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts/data/adt_unpack.py"), "--incoming", str(inc),
                        "--out", args.raw], check=True)


if __name__ == "__main__":
    main()
