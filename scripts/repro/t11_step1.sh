#!/usr/bin/env bash
# T11 step 1 (its pre-registration): time / memory on one PO-val 1000-frame clip, WorldTrack-64 + flag.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/server_env.sh
RUN="${FF3D_RUN_DIR:?run via scripts/launch.sh}"
PY=third_party/spatracker2/.venv/bin/python
$PY -m ff3d.baselines.spatracker2_runner --inputs data/po_long/valA_T1000/ani10_new_f.npz --num-frames 1000 \
  --out "$RUN/probe/T1000" | tee -a "$RUN/probe.jsonl"
bash scripts/repro/worldtrack.sh spatracker2 64
.venv/bin/python scripts/repro/t11_gate.py --run "$RUN"
