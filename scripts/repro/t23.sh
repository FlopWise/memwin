#!/usr/bin/env bash
# T23 (its pre-registration) interleaved uniform grids, and the validation predictions of T24
# (its pre-registration).
#   select uq|od: M in {1,2,4,8} and memory windows (Tab. 1 configuration) on PO-valA-500 / -1000 (validation only;
#     runs test/T23_select_{uq,od}). choose (CPU, run test/T23_select): selected.json; also T24's lambda (run
#     test/T24_select). test uq|od: the selected M and M = 1 on the Tab. 1 sets with --save-cams (only after
#     selected.json; models with M = 1 exit). score (CPU): ff3d.eval.t23 and ff3d.eval.t24 test.
# Submit (the GPU cluster): bash scripts/repro/t23.sh --submit-select | --submit-choose | --submit-test | --submit-score
set -euo pipefail
cd "$(dirname "$0")/../.."
SEL=runs/test/T23_select
TEST="po_test500:data/po_long/test_T500:500 po_test1000:data/po_long/test_T1000:1000 po_test2000:data/po_long/test_T2000:2000 dr_test300:data/dr_long/test_T300:300 drlate600:data/dr_long/test_late_T600:600 adt300:data/worldtrack/worldtrack_release/adt_mini:300 pstudio150:data/tapvid3d/pstudio:150 adtlong1000:data/adt_long/T1000:1000 adtlong2000:data/adt_long/T2000:2000"
declare -A METHOD=([uq]=uniquery4r [od]=opend4rt32) K=([uq]=64 [od]=32) UP=([uq]=UQ [od]=OD)
declare -A WIN=([uq]="reanchor --policy fixed --L 32 --mem 8" [od]="memwin_opend4rt --L 23 --mem 8")

case "${1:-}" in
  --submit-select)
    for m in uq od; do bash scripts/launch.sh --time 4:00:00 "test/T23_select_$m" 1 -- bash scripts/repro/t23.sh select $m; done
    exit 0 ;;
  --submit-choose)
    bash scripts/launch.sh --time 1:00:00 --cpus 4 --mem 32G test/T23_select 1 -- bash scripts/repro/t23.sh choose
    exit 0 ;;
  --submit-test)
    test -f "$SEL/selected.json" || { echo "no $SEL/selected.json" >&2; exit 1; }
    for m in uq od; do bash scripts/launch.sh --time 10:00:00 "test/T23_$m" 1 -- bash scripts/repro/t23.sh test $m; done
    exit 0 ;;
  --submit-score)
    bash scripts/launch.sh --time 4:00:00 --cpus 8 --mem 64G test/T23_score 1 -- bash scripts/repro/t23.sh score
    exit 0 ;;
esac

R0="${FF3D_RUN_DIR:?run via scripts/launch.sh}"
fail=0
run() {  # <subdir> <method> <set> <glob> <T> [args...]
  local sub="$1"; shift
  FF3D_RUN_DIR="$R0/$sub" bash scripts/repro/tracks.sh "$@" || { echo "FAILED $sub $2"; fail=1; }
}
case "$1" in
  select)
    m="$2"
    for T in 500 1000; do
      for M in 1 2 4 8; do run "M$M" "${METHOD[$m]}" "valA$T" "data/po_long/valA_T$T/*.npz" "$T" --uniform "${K[$m]}" --multigrid "$M"; done
      read -r wm wargs <<< "${WIN[$m]}"
      run windows "$wm" "valA$T" "data/po_long/valA_T$T/*.npz" "$T" $wargs
    done ;;
  choose)
    .venv/bin/python scripts/repro/t23_select.py --out "$R0"
    .venv/bin/python -m ff3d.eval.t24 select --out runs/test/T24_select ;;
  test)
    m="$2"
    M=$(.venv/bin/python -c "import json; print(json.load(open('$SEL/selected.json'))['selected']['${UP[$m]}'])")
    [ "$M" -gt 1 ] || { echo "${UP[$m]}: selected M = 1, no test (pre-registered)"; exit 0; }
    for s in $TEST; do IFS=: read -r n d T <<< "$s"
      run multi "${METHOD[$m]}" "$n" "$d/*.npz" "$T" --uniform "${K[$m]}" --multigrid "$M" --save-cams
      run uniform "${METHOD[$m]}" "$n" "$d/*.npz" "$T" --uniform "${K[$m]}"
    done ;;
  score)
    .venv/bin/python -m ff3d.eval.t23 --root runs/test --out "$R0" || fail=1
    .venv/bin/python -m ff3d.eval.t24 test --select runs/test/T24_select/selected.json --out "$R0" || fail=1 ;;
  *) echo "unknown job $1" >&2; exit 1 ;;
esac
exit $fail
