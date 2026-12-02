"""T08: unpack relayed ADT files on the server exactly as projectaria_tools' dataset downloader does: sha1 check, zip
files extracted into <out>/<sequence>/, other files copied, the main VRS renamed to sequence_config.main.recording.
Input: data/raw/adt/_incoming/<sequence>/<type>__<filename> and the URL-free manifest(s) written by adt_relay.py.
  envs/adt/.venv/bin/python scripts/data/adt_unpack.py --incoming data/raw/adt/_incoming --out data/raw/adt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from zipfile import ZipFile, is_zipfile


def sha1(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--incoming", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-archives", action="store_true")
    args = ap.parse_args()
    inc, out = Path(args.incoming), Path(args.out)
    seqs, config = {}, None
    for mf in sorted(inc.glob("manifest_*.json")):
        m = json.loads(mf.read_text())
        config = m["sequence_config"]
        seqs.update(m["sequences"])
    for s, types in sorted(seqs.items()):
        dst = out / s
        done = dst / "_unpacked.json"
        state = json.loads(done.read_text()) if done.exists() else {}
        for t, meta in types.items():
            if state.get(t):
                continue
            f = inc / s / f"{t}__{meta['filename']}"
            if not f.exists():
                print(json.dumps({"seq": s, "type": t, "status": "missing"}), flush=True)
                continue
            if sha1(f) != meta["sha1sum"]:
                print(json.dumps({"seq": s, "type": t, "status": "sha1 mismatch"}), flush=True)
                continue
            dst.mkdir(parents=True, exist_ok=True)
            if is_zipfile(f):
                with ZipFile(f) as z:
                    z.extractall(dst)
            else:
                shutil.copyfile(f, dst / meta["filename"])
            if t == "main_vrs" and (dst / meta["filename"]).exists():
                shutil.move(str(dst / meta["filename"]), str(dst / config["main"]["recording"]))
            state[t] = True
            done.write_text(json.dumps(state))
            if not args.keep_archives:
                f.unlink()
            print(json.dumps({"seq": s, "type": t, "status": "ok"}), flush=True)


if __name__ == "__main__":
    main()
