#!/usr/bin/env bash
# R5 / T26: uniform-K and memory-window predictions of one model on the sets of configs/t26_spec.json whose clips exist
# (Tab. 1 configurations; finished clips are skipped by the runners).
# Usage (via launch.sh, 1 GPU): bash scripts/repro/r5_preds.sh uq|od|arc [set ...]
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/server_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
m="$1"; shift
# All batches of one model share runs/test/R5_<m>/{uniform,windows} (t26_spec.json); this job's log stays in its own run dir.
: "${FF3D_RUN_DIR:?run via scripts/launch.sh}"
R0="$(readlink -f runs)/test/R5_$m"
case "$m" in
  uq)  UM="uniquery4r --uniform 64"; WM="reanchor --policy fixed --L 32 --mem 8" ;;
  od)  UM="opend4rt32 --uniform 32"; WM="memwin_opend4rt --L 23 --mem 8" ;;
  arc) UM="arc4rc --uniform 128"; WM="memwin_arc4rc --L 16 --mem 8" ;;
esac
SETS=("$@"); [ ${#SETS[@]} -gt 0 ] || SETS=(valA500 valA1000 drlate600 po_test1000 po_test2000 adtlong1000 adtlong2000 hot3d500 hot3d1000)
fail=0
for s in "${SETS[@]}"; do
  read -r g T < <(.venv/bin/python -c "import json,sys; c=json.load(open('configs/t26_spec.json'))[sys.argv[1]]; print(c['gt'],c['T'])" "$s")
  [ -n "$(ls "$g"/*.npz 2>/dev/null | head -1)" ] || { echo "no clips for $s"; fail=1; continue; }
  for v in uniform windows; do
    if [ $v = uniform ]; then a=($UM); else a=($WM); fi
    meth="${a[0]}"; args=("${a[@]:1}")
    FF3D_RUN_DIR="$R0/$v" bash scripts/repro/tracks.sh "$meth" "$s" "$g/*.npz" "$T" "${args[@]}" || { echo "FAILED $m $v $s"; fail=1; }
  done
done
exit $fail
