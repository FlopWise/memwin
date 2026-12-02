#!/usr/bin/env bash
# T25: the other strategies on HOT3D-Long (results in runs/test/R5_<m>/<v>). Usage: bash scripts/repro/t25_extra.sh p4d|anchor|whole <set> ...
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/server_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
: "${FF3D_RUN_DIR:?run via scripts/launch.sh}"
what="$1"; shift; R="$(readlink -f runs)/test"; fail=0
for s in "$@"; do
  T="${s#hot3d}"; g="data/hot3d/T$T/*.npz"
  case "$what" in
    p4d)    FF3D_RUN_DIR="$R/R5_p4d/official" bash scripts/repro/tracks.sh point4d "$s" "$g" "$T" || fail=1
            FF3D_RUN_DIR="$R/R5_p4d/uniform48" bash scripts/repro/tracks.sh point4d "$s" "$g" "$T" --uniform 48 || fail=1 ;;
    anchor) FF3D_RUN_DIR="$R/R5_od/anchor" bash scripts/repro/tracks.sh opend4rt32 "$s" "$g" "$T" || fail=1 ;;
    whole)  FF3D_RUN_DIR="$R/R5_uq/whole" bash scripts/repro/tracks.sh uniquery4r "$s" "$g" "$T" || fail=1 ;;
  esac
done
exit $fail
