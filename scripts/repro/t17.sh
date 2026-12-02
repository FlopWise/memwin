#!/usr/bin/env bash
# T17 (its pre-registration): motion-adaptive keyframes (--adaptive rho:stat) at budget K and K + 16.
#   select uq|od: the 4-configuration grid on PO-valA-500 / -1000 (validation only; runs test/T17_select_{uq,od}); then
#   choose (CPU, run test/T17_select) writes selected.json. test uq|od: the selected configuration and uniform-K at the
#   same budget, same platform, on the Tab. 1 sets (only after selected.json exists).
# Submit (the GPU cluster): bash scripts/repro/t17.sh --submit-select | --submit-test
set -euo pipefail
cd "$(dirname "$0")/../.."
SEL=runs/test/T17_select
TEST="po_test500:data/po_long/test_T500:500 po_test1000:data/po_long/test_T1000:1000 po_test2000:data/po_long/test_T2000:2000 dr_test300:data/dr_long/test_T300:300 drlate600:data/dr_long/test_late_T600:600 adt300:data/worldtrack/worldtrack_release/adt_mini:300 pstudio150:data/tapvid3d/pstudio:150 adtlong1000:data/adt_long/T1000:1000 adtlong2000:data/adt_long/T2000:2000"
declare -A METHOD=([uq]=uniquery4r [od]=opend4rt32)
declare -A BUDGETS=([uq]="64 80" [od]="32 48")

case "${1:-}" in
  --submit-select)
    bash scripts/launch.sh --time 4:00:00 test/T17_select_uq 1 -- bash scripts/repro/t17.sh select uq
    bash scripts/launch.sh --time 4:00:00 test/T17_select_od 1 -- bash scripts/repro/t17.sh select od
    exit 0 ;;
  --submit-choose)
    bash scripts/launch.sh --time 0:30:00 --cpus 4 --mem 16G test/T17_select 1 -- bash scripts/repro/t17.sh choose
    exit 0 ;;
  --submit-test)
    test -f "$SEL/selected.json" || { echo "no $SEL/selected.json" >&2; exit 1; }
    bash scripts/launch.sh --time 8:00:00 test/T17_uq 1 -- bash scripts/repro/t17.sh test uq
    bash scripts/launch.sh --time 10:00:00 test/T17_od 1 -- bash scripts/repro/t17.sh test od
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
    for T in 500 1000; do for K in ${BUDGETS[$m]}; do for r in 0.25 0.5; do for s in mean p90; do
      run "${m}_K${K}_${r}_$s" "${METHOD[$m]}" "valA$T" "data/po_long/valA_T$T/*.npz" "$T" --uniform "$K" --adaptive "$r:$s"
    done; done; done; done ;;
  choose) .venv/bin/python scripts/repro/t17_select.py --runs runs/test/T17_select_uq runs/test/T17_select_od --out "$R0" ;;
  test)
    m="$2"
    for K in ${BUDGETS[$m]}; do
      cfg=$(.venv/bin/python -c "import json; print(json.load(open('$SEL/selected.json'))['selected']['${m}_K$K'])")
      for s in $TEST; do IFS=: read -r n d T <<< "$s"
        run "adaptive$K" "${METHOD[$m]}" "$n" "$d/*.npz" "$T" --uniform "$K" --adaptive "$cfg"
        run "uniform$K" "${METHOD[$m]}" "$n" "$d/*.npz" "$T" --uniform "$K"
      done
    done ;;
  score) .venv/bin/python -m ff3d.eval.t17 --root runs/test --out "$R0" ;;   # CPU; after both test jobs
  *) echo "unknown job $1" >&2; exit 1 ;;
esac
exit $fail
