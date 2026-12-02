#!/usr/bin/env bash
# T11 step 2 (its pre-registration): SpatialTrackerV2 on the test sets; refuses to run unless the step-1 flag
# passed (runs/test/T11_step1_a2/gate.json). Usage (via launch.sh, 1 GPU): bash scripts/repro/t11_test.sh <a|b>
#   a = DR-late-600, PO-500, PO-1000, DR-300, ADT-300, PStudio-150; b = PO-2000, ADT-long-1000, ADT-long-2000
set -o pipefail
cd "$(dirname "$0")/../.."
source scripts/server_env.sh
R0="${FF3D_RUN_DIR:?run via scripts/launch.sh}"
.venv/bin/python -c "import json, sys; sys.exit(0 if json.load(open('runs/test/T11_step1_a2/gate.json'))['pass'] else 1)" \
  || { echo "step-1 flag not passed" >&2; exit 2; }
case "$1" in
  a) SETS="drlate600:data/dr_long/test_late_T600:600 po_test500:data/po_long/test_T500:500 po_test1000:data/po_long/test_T1000:1000
dr_test300:data/dr_long/test_T300:300 adt300:data/worldtrack/worldtrack_release/adt_mini:300 pstudio150:data/tapvid3d/pstudio:150" ;;
  b) SETS="po_test2000:data/po_long/test_T2000:2000 adtlong1000:data/adt_long/T1000:1000 adtlong2000:data/adt_long/T2000:2000" ;;
  *) echo "unknown $1" >&2; exit 2 ;;
esac
fail=0
for spec in $SETS; do
  IFS=: read -r n d T <<< "$spec"
  FF3D_RUN_DIR="$R0" bash scripts/repro/tracks.sh spatracker2 "$n" "$d/*.npz" "$T" || { echo "FAILED $n"; fail=1; }
done
[ $fail = 0 ]
