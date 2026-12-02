#!/usr/bin/env bash
# T10 step 2 (its pre-registration): 4RC uniform-K (K in 16 32 64 128) and memory windows (M8, L in 16 32) on PO-valA
# at 500 and 1000 frames, then the mechanical selection (scripts/repro/t10_select.py -> selected.json).
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/server_env.sh
RUN="${FF3D_RUN_DIR:?run via scripts/launch.sh}"
for T in 500 1000; do
  g="data/po_long/valA_T$T/*.npz"
  for K in 16 32 64 128; do FF3D_RUN_DIR="$RUN/uniform$K" bash scripts/repro/tracks.sh arc4rc valA$T "$g" $T --uniform $K; done
  for L in 16 32; do FF3D_RUN_DIR="$RUN/memwin_L${L}_M8" bash scripts/repro/tracks.sh memwin_arc4rc valA$T "$g" $T --L $L --mem 8; done
done
.venv/bin/python scripts/repro/t10_select.py --run "$RUN"
