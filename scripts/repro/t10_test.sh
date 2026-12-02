#!/usr/bin/env bash
# T10 step 3 (its pre-registration): 4RC on the test sets with the settings selected in step 2
# (runs/test/T10_select/selected.json); refuses to run before step 1 passed and step 2 selected.
# Usage (via launch.sh, 1 GPU): bash scripts/repro/t10_test.sh <uniform|memwin|whole_a|whole_b>
#   whole_a = DR-late-600, PO-500, DR-300; whole_b = ADT-300, PStudio-150. Whole clip is not run on the 1000/2000-frame
#   sets: a 1000-frame clip does not fit in 95.6 GiB (step-1 probe); reported as OOM.
set -o pipefail
cd "$(dirname "$0")/../.."
source scripts/server_env.sh
R0="${FF3D_RUN_DIR:?run via scripts/launch.sh}"
SEL=runs/test/T10_select/selected.json
[[ -f $SEL ]] || { echo "no $SEL (step 2 not done)" >&2; exit 2; }
K=$(.venv/bin/python -c "import json; print(json.load(open('$SEL'))['uniform_K'])")
L=$(.venv/bin/python -c "import json; print(json.load(open('$SEL'))['memwin_L'])")
echo "selected: uniform K=$K, memory windows L=$L M=8"
ALL="drlate600:data/dr_long/test_late_T600:600 po_test500:data/po_long/test_T500:500 po_test1000:data/po_long/test_T1000:1000
po_test2000:data/po_long/test_T2000:2000 dr_test300:data/dr_long/test_T300:300 adt300:data/worldtrack/worldtrack_release/adt_mini:300
pstudio150:data/tapvid3d/pstudio:150 adtlong1000:data/adt_long/T1000:1000 adtlong2000:data/adt_long/T2000:2000"
case "$1" in
  uniform) M=arc4rc; X=(--uniform "$K"); SETS=$ALL ;;
  memwin)  M=memwin_arc4rc; X=(--L "$L" --mem 8); SETS=$ALL ;;
  whole_a) M=arc4rc; X=(); SETS="drlate600:data/dr_long/test_late_T600:600 po_test500:data/po_long/test_T500:500 dr_test300:data/dr_long/test_T300:300" ;;
  whole_b) M=arc4rc; X=(); SETS="adt300:data/worldtrack/worldtrack_release/adt_mini:300 pstudio150:data/tapvid3d/pstudio:150" ;;
  *) echo "unknown $1" >&2; exit 2 ;;
esac
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
fail=0
for spec in $SETS; do
  IFS=: read -r n d T <<< "$spec"
  FF3D_RUN_DIR="$R0" bash scripts/repro/tracks.sh $M "$n" "$d/*.npz" "$T" "${X[@]}" || { echo "FAILED $n"; fail=1; }
done
[ $fail = 0 ]
