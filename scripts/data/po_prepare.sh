#!/usr/bin/env bash
# PointOdyssey test + val on a small disk: download the official tarballs (download_eval.sh, sha256 in PROVENANCE.tsv),
# extract only what make_po_long.py reads (anno.npz, rgbs/), delete the tarballs, then build the long test clips with
# the recorded commands (results/runs/data/po_test_T2000/meta.json and the T01 data steps).
# Usage (CPU job): bash scripts/data/po_prepare.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/server_env.sh
bash scripts/data/download_eval.sh pointodyssey
raw="$FF3D_DATA/raw/pointodyssey"
mkdir -p data/pointodyssey
for s in test val; do
  [[ -f "$raw/$s.tar.gz" ]] || { echo "have $s (extracted)"; continue; }
  tar -xzf "$raw/$s.tar.gz" -C data/pointodyssey --wildcards '*/anno.npz' '*/rgbs/*'
  rm -f "$raw/$s.tar.gz"
done
ls data/pointodyssey/test | head -3; du -sh data/pointodyssey/*
for T in 500 1000 2000; do
  [[ -d data/po_long/test_T$T ]] || .venv/bin/python scripts/data/make_po_long.py --root data/pointodyssey --split test --frames $T --start 0 --out data/po_long/test_T$T
  echo "test_T$T $(ls data/po_long/test_T$T | grep -c npz)"
done
du -sh data/po_long
