#!/usr/bin/env bash
# T29 (its pre-registration): OpenD4RT, each uniform-32 frame predicted from its own clip under four context
# rules, on HOT3D-Long. Results in runs/test/T29_ctx/<rule>. Usage (via launch.sh, 1 RTX 3090 = am):
#   [RULES="official shifted"] bash scripts/repro/t29_ctx.sh [set ...]     (default: all four rules; hot3d1000 hot3d500)
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/server_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
: "${FF3D_RUN_DIR:?run via scripts/launch.sh}"
.venv/bin/python -m ff3d.methods.context_clips || exit 1
R="$(readlink -f runs)/test/T29_ctx"; fail=0
SETS=("$@"); [ ${#SETS[@]} -gt 0 ] || SETS=(hot3d1000 hot3d500)
for s in "${SETS[@]}"; do
  T="${s#hot3d}"
  for rule in ${RULES:-official spread shifted strided}; do
    FF3D_RUN_DIR="$R/$rule" bash scripts/repro/tracks.sh opend4rt32 "$s" "data/hot3d/T$T/*.npz" "$T" --uniform 32 --context "$rule" \
      || { echo "FAILED $rule $s"; fail=1; }
  done
done
exit $fail
