#!/usr/bin/env bash
# T14 (its pre-registration): re-run the Tab. 1 strategies with camera output (--save-cams) on ADT-300,
# ADT-long-1000, PO-1000, DR-late-600; scoring by ff3d.eval.t14 (job "score", CPU).
# Usage (via launch.sh): bash scripts/repro/t14.sh <job>    Submit the GPU jobs (the GPU cluster): bash scripts/repro/t14.sh --submit
set -euo pipefail
cd "$(dirname "$0")/../.."
A=adt300:data/worldtrack/worldtrack_release/adt_mini:300
AL=adtlong1000:data/adt_long/T1000:1000
P=po_test1000:data/po_long/test_T1000:1000
D=drlate600:data/dr_long/test_late_T600:600
ALL="$A $AL $P $D"

if [[ "${1:-}" == --submit ]]; then
  # UniQuery4R: torch 2.8 (whole clip on the B200 under the 97871 MiB cap, as Tab. 1); OpenD4RT / Point4D: torch 2.6.
  bash scripts/launch.sh --time 3:00:00 test/T14_uq_whole 1 -- bash scripts/repro/t14.sh uq_whole
  bash scripts/launch.sh --time 3:00:00 test/T14_uq 1 -- bash scripts/repro/t14.sh uq
  for s in adt300 adtlong1000 po_test1000 drlate600; do
    bash scripts/launch.sh --time 10:00:00 "test/T14_od_official_$s" 1 -- bash scripts/repro/t14.sh od_official "$s"
  done
  bash scripts/launch.sh --time 5:00:00 test/T14_od 1 -- bash scripts/repro/t14.sh od
  bash scripts/launch.sh --time 8:00:00 test/T14_p4d 1 -- bash scripts/repro/t14.sh p4d
  exit 0
fi

R0="${FF3D_RUN_DIR:?run via scripts/launch.sh}"
fail=0
run() {  # <subdir> <method> <set spec> [args...]
  local sub="$1" m="$2"; IFS=: read -r n d T <<< "$3"; shift 3
  local g="$d/*.npz"; [[ "$d" == *.npz ]] && g="$d"   # a single file (smoke test)
  FF3D_RUN_DIR="$R0/$sub" bash scripts/repro/tracks.sh "$m" "$n" "$g" "$T" --save-cams "$@" || { echo "FAILED $sub $n"; fail=1; }
}
p4d_hw() { [[ "$1" == adt* ]] && echo "--image-hw 518 518"; }

case "$1" in
  uq_whole)    for s in $A $P $D; do run whole uniquery4r "$s"; done ;;
  uq)          for s in $ALL; do run memwin reanchor "$s" --policy fixed --L 32 --mem 8; run uniform64 uniquery4r "$s" --uniform 64; done ;;
  od_official) for s in $ALL; do [[ "$s" == "$2":* ]] && run official opend4rt32 "$s"; done ;;
  od)          for s in $ALL; do run memwin memwin_opend4rt "$s" --L 23 --mem 8; run uniform32 opend4rt32 "$s" --uniform 32; done ;;
  p4d)
               for s in $ALL; do run chunk point4d "$s" $(p4d_hw "$s"); done
               for s in $A $P $D; do run uniform48 point4d "$s" --uniform 48 $(p4d_hw "$s"); done ;;
  smoke)       # one 64-frame PO clip per strategy (not a test result; checks the camera code paths), then t14 scoring
               f=$(ls data/worldtrack/worldtrack_release/po_mini/*.npz | head -1); S="po_mini:$f:64"
               run whole uniquery4r "$S"; run memwin reanchor "$S" --policy fixed --L 32 --mem 8
               run uniform16 uniquery4r "$S" --uniform 16; run official opend4rt32 "$S"
               run memwin_od memwin_opend4rt "$S" --L 23 --mem 8; run uniform16_od opend4rt32 "$S" --uniform 16
               run chunk point4d "$S"; run uniform16_p4d point4d "$S" --uniform 16
               .venv/bin/python - "$R0" "$(dirname "$f")" <<'PY'
import json, sys
from ff3d.eval.t14 import run_set
R, g = sys.argv[1], sys.argv[2]
runs = {k: f"{R}/{k}" for k in ["whole", "memwin", "uniform16", "official", "memwin_od", "uniform16_od", "chunk", "uniform16_p4d"]}
r = run_set("po_mini", {"gt": g, "T": 64, "runs": runs})
print(json.dumps(r["summary"], indent=1))
PY
               ;;
  score)       .venv/bin/python -m ff3d.eval.t14 --spec configs/t14_spec.json --out "$R0" ;;
  *) echo "unknown job $1" >&2; exit 1 ;;
esac
exit $fail
