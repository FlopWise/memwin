#!/usr/bin/env bash
# T12 (G4, its pre-registration): Point4D uniform-48 and OpenD4RT-48 uniform-48 on the seven sets of Tab. 1.
# Usage (via launch.sh, 1 GPU): bash scripts/repro/t12.sh <point4d|od48>
set -o pipefail
cd "$(dirname "$0")/../.."
R0="${FF3D_RUN_DIR:?run via scripts/launch.sh}"
fail=0
for spec in po_test500:data/po_long/test_T500:500 po_test1000:data/po_long/test_T1000:1000 \
            po_test2000:data/po_long/test_T2000:2000 dr_test300:data/dr_long/test_T300:300 \
            drlate600:data/dr_long/test_late_T600:600 adt300:data/worldtrack/worldtrack_release/adt_mini:300 \
            pstudio150:data/tapvid3d/pstudio:150; do
  IFS=: read -r n d T <<< "$spec"
  case "$1" in
    point4d) X=(--uniform 48); [[ $n == adt300 ]] && X+=(--image-hw 518 518)   # square frames, as ADT-300 in T01
             FF3D_RUN_DIR="$R0" bash scripts/repro/tracks.sh point4d "$n" "$d/*.npz" "$T" "${X[@]}" || { echo "FAILED $n"; fail=1; } ;;
    od48)    FF3D_RUN_DIR="$R0" bash scripts/repro/tracks.sh opend4rt48 "$n" "$d/*.npz" "$T" --uniform 48 || { echo "FAILED $n"; fail=1; } ;;
    *) echo "unknown $1" >&2; exit 2 ;;
  esac
done
[ $fail = 0 ]
