#!/usr/bin/env bash
# T22 (its pre-registration): SpatialTrackerV2 with the Offline checkpoint at S_wind 200 (V-off200) or the
# Online checkpoint (V-online). Usage (via launch.sh, 1 GPU):
#   bash scripts/repro/t22.sh select          # step 1: both variants on PO-valA 500 / 1000, writes selected.json
#   bash scripts/repro/t22.sh gate            # step 2: selected variant on WorldTrack-64 + T11 flag rule
#   bash scripts/repro/t22.sh test <a|b>      # step 3: test sets (sets a / b as T11); refuses unless gate passed
set -o pipefail
cd "$(dirname "$0")/../.."
source scripts/server_env.sh
R0="${FF3D_RUN_DIR:?run via scripts/launch.sh}"
declare -A ARGS=([off200]="--checkpoint offline --s-wind 200 --overlap 4" [online]="--checkpoint online --s-wind 20 --overlap 6")
case "$1" in
  select)
    for v in off200 online; do
      for T in 500 1000; do
        FF3D_RUN_DIR="$R0/$v" bash scripts/repro/tracks.sh spatracker2 "valA$T" "data/po_long/valA_T$T/*.npz" "$T" ${ARGS[$v]}
      done
    done
    .venv/bin/python scripts/repro/t22_select.py --run "$R0" ;;
  gate)
    v=$(.venv/bin/python -c "import json; print(json.load(open('runs/test/T22_select/selected.json'))['selected'] or '')")
    [ -n "$v" ] || { echo "no eligible variant" >&2; exit 2; }
    echo "variant $v"
    bash scripts/repro/worldtrack.sh spatracker2 64 ${ARGS[$v]}
    .venv/bin/python scripts/repro/t11_gate.py --run "$R0" ;;
  test)
    .venv/bin/python -c "import json, sys; sys.exit(0 if json.load(open('runs/test/T22_gate/gate.json'))['pass'] else 1)" \
      || { echo "step-2 flag not passed" >&2; exit 2; }
    v=$(.venv/bin/python -c "import json; print(json.load(open('runs/test/T22_select/selected.json'))['selected'])")
    case "$2" in
      a) SETS="drlate600:data/dr_long/test_late_T600:600 po_test500:data/po_long/test_T500:500 po_test1000:data/po_long/test_T1000:1000
dr_test300:data/dr_long/test_T300:300 adt300:data/worldtrack/worldtrack_release/adt_mini:300 pstudio150:data/tapvid3d/pstudio:150" ;;
      b) SETS="po_test2000:data/po_long/test_T2000:2000 adtlong1000:data/adt_long/T1000:1000 adtlong2000:data/adt_long/T2000:2000" ;;
      *) echo "unknown $2" >&2; exit 2 ;;
    esac
    fail=0
    for spec in $SETS; do
      IFS=: read -r n d T <<< "$spec"
      FF3D_RUN_DIR="$R0" bash scripts/repro/tracks.sh spatracker2 "$n" "$d/*.npz" "$T" ${ARGS[$v]} || { echo "FAILED $n"; fail=1; }
    done
    [ $fail = 0 ] ;;
  *) echo "unknown $1" >&2; exit 2 ;;
esac
