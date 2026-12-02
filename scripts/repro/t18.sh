#!/usr/bin/env bash
# T18 (its pre-registration): density at a fixed span (part 1, WorldTrack-64) and span at a fixed frame
# count (part 2, first S frames of PO-1000 / ADT-long-1000). Strategy settings as Tab. 1 (frozen).
# Usage (via launch.sh): bash scripts/repro/t18.sh <job>    Submit all (the GPU cluster): bash scripts/repro/t18.sh --submit
set -euo pipefail
cd "$(dirname "$0")/../.."
WT=data/worldtrack/worldtrack_release
P1="adt_mini po_mini pstudio_mini ds_mini"
SPANS="64 128 256 512 1000"
P2="po1000:data/po_long/test_T1000 adtlong1000:data/adt_long/T1000"

if [[ "${1:-}" == --submit ]]; then
  # UniQuery4R: torch 2.8 (any GPU); whole clip of the longer spans on the B200 under the 97871 MiB cap, as Tab. 1.
  # OpenD4RT / Point4D: torch 2.6 (no Blackwell kernels).
  bash scripts/launch.sh --time 8:00:00 test/T18_uq 1 -- bash scripts/repro/t18.sh uq
  bash scripts/launch.sh --time 8:00:00 test/T18_uq_whole 1 -- bash scripts/repro/t18.sh uq_whole
  bash scripts/launch.sh --time 10:00:00 test/T18_od 1 -- bash scripts/repro/t18.sh od
  bash scripts/launch.sh --time 4:00:00 test/T18_p4d 1 -- bash scripts/repro/t18.sh p4d
  exit 0
fi

R0="${FF3D_RUN_DIR:?run via scripts/launch.sh}"
fail=0
run() {  # <subdir> <method> <set> <glob> <T> [args...]: predictions and metrics in $R0/<subdir>
  local sub="$1"; shift
  FF3D_RUN_DIR="$R0/$sub" bash scripts/repro/tracks.sh "$@" || { echo "FAILED $sub $2"; fail=1; }
}
p4d_hw() { [[ "$1" == adt* ]] && echo "--image-hw 518 518"; }

case "$1" in
  uq)
    for s in $P1; do
      for K in 8 16 32; do run uniform$K uniquery4r "$s" "$WT/$s/*.npz" 64 --uniform "$K"; done
      run whole uniquery4r "$s" "$WT/$s/*.npz" 64
    done
    for p in $P2; do IFS=: read -r n d <<< "$p"; for S in $SPANS; do
      run uniform32 uniquery4r "${n}_S$S" "$d/*.npz" "$S" --uniform 32
      run memwin reanchor "${n}_S$S" "$d/*.npz" "$S" --policy fixed --L 32 --mem 8
      (( S <= 128 )) && run whole uniquery4r "${n}_S$S" "$d/*.npz" "$S"
    done; done ;;
  uq_whole)
    for p in $P2; do IFS=: read -r n d <<< "$p"; for S in 256 512 1000; do
      run whole uniquery4r "${n}_S$S" "$d/*.npz" "$S"
    done; done ;;
  od)
    for s in $P1; do
      for K in 8 16 32; do run uniform$K opend4rt32 "$s" "$WT/$s/*.npz" 64 --uniform "$K"; done
      run official opend4rt32 "$s" "$WT/$s/*.npz" 64
    done
    for p in $P2; do IFS=: read -r n d <<< "$p"; for S in $SPANS; do
      run uniform32 opend4rt32 "${n}_S$S" "$d/*.npz" "$S" --uniform 32
      run memwin memwin_opend4rt "${n}_S$S" "$d/*.npz" "$S" --L 23 --mem 8
    done; done ;;
  p4d)
    for s in $P1; do
      for K in 8 16 32 48; do run uniform$K point4d "$s" "$WT/$s/*.npz" 64 --uniform "$K" $(p4d_hw "$s"); done
      run chunk point4d "$s" "$WT/$s/*.npz" 64 $(p4d_hw "$s")
    done ;;
  *) echo "unknown job $1" >&2; exit 1 ;;
esac
exit $fail
