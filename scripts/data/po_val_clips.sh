#!/usr/bin/env bash
# PO validation clips (recorded commands, E01 / T10): make_po_long --split val, then valA = the 8 sequences of the logged valA runs.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/server_env.sh
A="ani10_new_f ani16_new_ ani1_new_ cnb_dlab_0215_ego2 egobody_3rd r1_new_ scene_d78_ego1 scene_recording_20210910_S05_S06_0_ego1"
for T in 500 1000; do
  [[ -d data/po_long/val_T$T ]] || .venv/bin/python scripts/data/make_po_long.py --root data/pointodyssey --split val --frames $T --start 0 --out data/po_long/val_T$T
  mkdir -p data/po_long/valA_T$T
  for s in $A; do ln -sfn "$(readlink -f data/po_long/val_T$T/$s.npz)" "data/po_long/valA_T$T/$s.npz"; done
  echo "valA_T$T $(ls data/po_long/valA_T$T | wc -l)"
done
