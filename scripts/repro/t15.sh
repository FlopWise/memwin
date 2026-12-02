#!/usr/bin/env bash
# T15 (its pre-registration): Point4D chunk-and-chain oracles.
#   requery: default-path check on one sequence, then the (c) re-query oracle on the four sets (GPU, torch 2.6: H100/A100)
#   analysis: oracles (a), (b) and the decomposition incl. (c) (CPU; run after requery)
# Submit (the GPU cluster): bash scripts/repro/t15.sh --submit
set -euo pipefail
cd "$(dirname "$0")/../.."
SETS="po_test1000:data/po_long/test_T1000:1000 drlate600:data/dr_long/test_late_T600:600 adt300:data/worldtrack/worldtrack_release/adt_mini:300 po_test2000:data/po_long/test_T2000:2000"

if [[ "${1:-}" == --submit ]]; then
  out=$(bash scripts/launch.sh --time 6:00:00 test/T15_point4d_requery 1 -- bash scripts/repro/t15.sh requery)
  echo "$out"
  exit 0
fi

case "$1" in
  requery)
    first=$(ls data/po_long/test_T1000/*.npz | head -1)
    # the plain chunk-and-chain is re-run on the same GPU (subdir chunk_ref) so that (c) - (b) is within one platform
    Q=()
    third_party/point4d/.venv/bin/python -m ff3d.methods.point4d_requery "$first" 130
    fail=0; R0="$FF3D_RUN_DIR"
    for s in $SETS; do
      IFS=: read -r n d T <<< "$s"
      X=("${Q[@]}"); [[ "$n" == adt300 ]] && X+=(--image-hw 518 518)
      bash scripts/repro/tracks.sh point4d "$n" "$d/*.npz" "$T" --oracle-requery "${X[@]}" || { echo "FAILED $n"; fail=1; }
      FF3D_RUN_DIR="$R0/chunk_ref" bash scripts/repro/tracks.sh point4d "$n" "$d/*.npz" "$T" "${X[@]}" || { echo "FAILED ref $n"; fail=1; }
    done
    exit $fail ;;
  analysis)
    .venv/bin/python -m ff3d.eval.t15 --spec configs/t15_spec.json --out "${FF3D_RUN_DIR:?run via scripts/launch.sh}" ;;
  *) echo "usage: t15.sh --submit | requery | analysis" >&2; exit 1 ;;
esac
