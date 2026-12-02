#!/usr/bin/env bash
# T08 GPU part on ADT-long-1000 / ADT-long-2000 (its pre-registration + amendment 2): the six frozen strategies of
# T04 (UQ whole clip dropped: memory) with the T04 settings, and the T06 K sweep on ADT-long-2000. One group per job.
# Usage (via launch.sh, 1 GPU): bash scripts/repro/t08_gpu.sh <uq|od|od_official|point4d|ksweep>
set -o pipefail
cd "$(dirname "$0")/../.."
R0="${FF3D_RUN_DIR:?run via scripts/launch.sh}"
SETS="adtlong1000:data/adt_long/T1000/*.npz:1000 adtlong2000:data/adt_long/T2000/*.npz:2000"
fail=0
run() {  # run <subdir> <method> <set spec> [args]
  local sub="$1" m="$2" spec="$3"; shift 3
  IFS=: read -r n g T <<< "$spec"
  FF3D_RUN_DIR="$R0/$sub" bash scripts/repro/tracks.sh "$m" "$n" "$g" "$T" "$@" || { echo "FAILED $sub $n"; fail=1; }
}
case "$1" in
  uq)          for s in $SETS; do run uq_memwin reanchor "$s" --policy fixed --L 32 --mem 8; run uq_uniform64 uniquery4r "$s" --uniform 64; done ;;
  od)          for s in $SETS; do run od_memwin memwin_opend4rt "$s" --L 23 --mem 8; run od_uniform32 opend4rt32 "$s" --uniform 32; done ;;
  od_official) for s in $SETS; do run od_official opend4rt32 "$s"; done ;;
  point4d)     for s in $SETS; do run point4d point4d "$s" --image-hw 518 518; done ;;   # square frames, as ADT-300 in T01
  ksweep)      s=${SETS#* }
               for K in 8 16 32 128 256; do run ksweep_uq/K$K uniquery4r "$s" --uniform $K; done
               for K in 8 16; do run ksweep_od/K$K opend4rt32 "$s" --uniform $K; done ;;   # K=64 / 32 = the main runs
  *) echo "unknown group $1" >&2; exit 2 ;;
esac
[ $fail = 0 ]
