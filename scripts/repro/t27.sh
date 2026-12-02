#!/usr/bin/env bash
# T27 (its pre-registration): UniQuery4R K ladder. Usage (1 GPU): bash scripts/repro/t27.sh <set> ...
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/server_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
: "${FF3D_RUN_DIR:?run via scripts/launch.sh}"
R="$(readlink -f runs)/test/T27_uq"; fail=0
for s in "$@"; do
  read -r g T < <(.venv/bin/python -c "import json,sys; c=json.load(open('configs/t26_spec.json'))[sys.argv[1]]; print(c['gt'],c['T'])" "$s")
  for K in 8 16 32 64 128 256; do
    FF3D_RUN_DIR="$R/K$K" bash scripts/repro/tracks.sh uniquery4r "$s" "$g/*.npz" "$T" --uniform "$K" || { echo "FAILED $s $K"; fail=1; }
  done
done
exit $fail
