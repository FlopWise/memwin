#!/usr/bin/env bash
# T13 (its pre-registration): regenerate the predictions of a T01–T07 test run whose predictions were lost
# with the the first GPU server, with the logged command (results/runs/test/<run>/meta.json) and frozen configuration.
# Usage (via launch.sh, run name test/T13r/<run>): bash scripts/repro/t13r.sh <run>
# Submit all (the GPU cluster): bash scripts/repro/t13r.sh --submit
set -euo pipefail
cd "$(dirname "$0")/../.."
S5="po_test1000:data/po_long/test_T1000:1000 po_test500:data/po_long/test_T500:500 dr_test300:data/dr_long/test_T300:300 adt300:data/worldtrack/worldtrack_release/adt_mini:300 pstudio150:data/tapvid3d/pstudio:150"
S6="po_test500:data/po_long/test_T500:500 po_test1000:data/po_long/test_T1000:1000 po_test2000:data/po_long/test_T2000:2000 dr_test300:data/dr_long/test_T300:300 adt300:data/worldtrack/worldtrack_release/adt_mini:300 pstudio150:data/tapvid3d/pstudio:150"
DR='data/dr_long/test_late_T600/*.npz'
P2='data/po_long/test_T2000/*.npz'

sets() {  # <sets> <backbone> <extra args...>: as the T01/T03/T05 commands
  local list="$1" bb="$2"; shift 2; local fail=0
  for s in $list; do
    IFS=: read -r n d T <<< "$s"
    X=("$@"); [[ "$bb" == point4d && "$n" == adt300 ]] && X=(--image-hw 518 518)
    bash scripts/repro/tracks.sh "$bb" "$n" "$d/*.npz" "$T" "${X[@]}" || { echo "FAILED $n"; fail=1; }
  done
  return $fail
}

# run name -> resource, time limit (about 1.5-2x the logged H200 time, A100 assumed ~2x slower)
declare -A RES=([T01_uq_whole]=gpu [T01_uq_memwin]=a100 [T05_uq_uniform64]=a100 [T01_od_official]=a100
  [T01_od_memwin]=a100 [T03_od_uniform32]=a100 [T01_point4d]=a100 [T02_uq_memwin]=a100 [T02_od_official]=a100
  [T02_od_memwin]=a100 [T02_point4d]=a100 [T04_uq]=a100 [T04_od]=a100
  [T04_uq_whole]=gpu)
declare -A TIME=([T01_uq_whole]=5:00:00 [T01_uq_memwin]=2:00:00 [T05_uq_uniform64]=1:30:00 [T01_od_official]=14:00:00
  [T01_od_memwin]=2:00:00 [T03_od_uniform32]=1:00:00 [T01_point4d]=6:00:00 [T02_uq_memwin]=1:00:00
  [T02_od_official]=4:00:00 [T02_od_memwin]=1:00:00 [T02_point4d]=2:00:00 [T04_uq]=4:00:00 [T04_od]=4:00:00
  [T04_uq_whole]=3:00:00)

if [[ "${1:-}" == --submit ]]; then
  for r in "${!RES[@]}"; do
    bash scripts/launch.sh --time "${TIME[$r]}" "test/T13r/$r" 1 -- bash scripts/repro/t13r.sh "$r"
  done
  exit 0
fi

R0="${FF3D_RUN_DIR:?run via scripts/launch.sh}"
case "$1" in
  T01_uq_whole)     sets "$S5" uniquery4r ;;
  T01_uq_memwin)    sets "$S5" reanchor --policy fixed --L 32 --mem 8 ;;
  T05_uq_uniform64) sets "$S6" uniquery4r --uniform 64 ;;
  T01_od_official)  sets "$S5" opend4rt32 ;;
  T01_od_memwin)    sets "$S5" memwin_opend4rt --L 23 --mem 8 ;;
  T03_od_uniform32) sets "$S6" opend4rt32 --uniform 32 ;;
  T01_point4d)      sets "$S5" point4d ;;
  T02_uq_memwin)    bash scripts/repro/tracks.sh reanchor po_test2000 "$P2" 2000 --policy fixed --L 32 --mem 8 ;;
  T02_od_official)  bash scripts/repro/tracks.sh opend4rt32 po_test2000 "$P2" 2000 ;;
  T02_od_memwin)    bash scripts/repro/tracks.sh memwin_opend4rt po_test2000 "$P2" 2000 --L 23 --mem 8 ;;
  T02_point4d)      bash scripts/repro/tracks.sh point4d po_test2000 "$P2" 2000 ;;
  T04_uq)
    fail=0
    FF3D_RUN_DIR=$R0/whole bash scripts/repro/tracks.sh uniquery4r drlate600 "$DR" 600 || fail=1
    FF3D_RUN_DIR=$R0/memwin bash scripts/repro/tracks.sh reanchor drlate600 "$DR" 600 --policy fixed --L 32 --mem 8 || fail=1
    FF3D_RUN_DIR=$R0/uniform64 bash scripts/repro/tracks.sh uniquery4r drlate600 "$DR" 600 --uniform 64 || fail=1
    FF3D_RUN_DIR=$R0/point4d bash scripts/repro/tracks.sh point4d drlate600 "$DR" 600 || fail=1
    exit $fail ;;
  T04_uq_whole)     bash scripts/repro/tracks.sh uniquery4r drlate600 "$DR" 600 ;;  # T04_uq's whole clip ran out of memory on the A100 80 GB
  T04_od)
    fail=0
    FF3D_RUN_DIR=$R0/memwin bash scripts/repro/tracks.sh memwin_opend4rt drlate600 "$DR" 600 --L 23 --mem 8 || fail=1
    FF3D_RUN_DIR=$R0/uniform32 bash scripts/repro/tracks.sh opend4rt32 drlate600 "$DR" 600 --uniform 32 || fail=1
    FF3D_RUN_DIR=$R0/official bash scripts/repro/tracks.sh opend4rt32 drlate600 "$DR" 600 || fail=1
    exit $fail ;;
  *) echo "unknown run $1" >&2; exit 1 ;;
esac
