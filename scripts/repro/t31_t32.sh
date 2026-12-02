#!/usr/bin/env bash
# T31 (its pre-registration): memory-window components on PointOdyssey validation.
# T32 (its pre-registration): memory windows for Point4D (M 8, L 39), validation sanity check, then test.
#   t31 uq|od|arc        variants on PO-val-1000 (+ PO-val-500 for uq, od); run test/T31_<m>
#   t32val               Point4D memory windows and chunk-and-chain on PO-val-1000; run test/T32_val (gate)
#   t32test <set ...>    Point4D memory windows on the named test sets; run test/T32_test_<k>
#   t32stats             paired with the logged chunk-and-chain and uniform-48 runs (CPU); run test/T32_stats
# Submit (the GPU cluster): bash scripts/repro/t31_t32.sh --submit-t31 | --submit-t32val | --submit-t32test | --submit-t32stats
set -euo pipefail
cd "$(dirname "$0")/../.."
P4D_RES="${P4D_RES:-gpu}"
declare -A SETDIR=([po_test500]=data/po_long/test_T500:500 [po_test1000]=data/po_long/test_T1000:1000
  [po_test2000]=data/po_long/test_T2000:2000 [dr_test300]=data/dr_long/test_T300:300
  [drlate600]=data/dr_long/test_late_T600:600 [adt300]=data/worldtrack/worldtrack_release/adt_mini:300
  [pstudio150]=data/tapvid3d/pstudio:150 [adtlong1000]=data/adt_long/T1000:1000 [adtlong2000]=data/adt_long/T2000:2000
  [hot3d500]=data/hot3d/T500:500 [hot3d1000]=data/hot3d/T1000:1000)
# logged references (metrics json per sequence): chunk-and-chain and uniform-48 (paper_tables.py STRATS)
declare -A CHUNK=([po_test500]=T01_point4d [po_test1000]=T01_point4d [po_test2000]=T02_point4d [dr_test300]=T01_point4d
  [drlate600]=T04_uq/point4d [adt300]=T01_point4d [pstudio150]=T01_point4d [adtlong1000]=T08_point4d/point4d
  [adtlong2000]=T08_point4d/point4d [hot3d500]=R5_p4d/official [hot3d1000]=R5_p4d/official)
declare -A UNI48=([po_test500]=T12_point4d_uniform48 [po_test1000]=T12_point4d_uniform48
  [po_test2000]=T12_point4d_uniform48 [dr_test300]=T12_point4d_uniform48 [drlate600]=T12_point4d_uniform48
  [adt300]=T12_point4d_uniform48 [pstudio150]=T12_point4d_uniform48 [hot3d500]=R5_p4d/uniform48
  [hot3d1000]=R5_p4d/uniform48)

case "${1:-}" in
  --submit-t31)
    for m in uq od; do bash scripts/launch.sh --time 4:00:00 "test/T31_$m" 1 -- bash scripts/repro/t31_t32.sh t31 $m; done
    bash scripts/launch.sh --time 4:00:00 test/T31_arc 1 -- bash scripts/repro/t31_t32.sh t31 arc
    exit 0 ;;
  --submit-t31uqmem)  # addendum B1 (UniQuery4R memory variants with paired intervals); resource as $2 (default am)
    bash scripts/launch.sh --time 4:00:00 test/T31_uqmem 1 -- bash scripts/repro/t31_t32.sh t31 uqmem
    exit 0 ;;
  --submit-t32val)
    bash scripts/launch.sh --time 3:00:00 test/T32_val 1 -- bash scripts/repro/t31_t32.sh t32val
    exit 0 ;;
  --submit-t32test)  # amendment A1: predictions only (scoring off) while the gate runs; <k> <resource> per group
    shift
    declare -A GRP=([1]="hot3d500 po_test2000" [2]="hot3d1000 adtlong2000 po_test500" [3]="adtlong1000 po_test1000 drlate600"
                    [4]="pstudio150 adt300 dr_test300")
    while [ $# -ge 2 ]; do
      bash scripts/launch.sh --time 10:00:00 "test/T32_test_$1" 1 -- bash scripts/repro/t31_t32.sh t32test ${GRP[$1]}
      shift 2
    done
    exit 0 ;;
  --submit-t32score)  # [run name] [sets...]: score only the named sets (all sets if none), e.g. while a group still runs
    shift; name="${1:-T32_score}"; [ $# -gt 0 ] && shift
    bash scripts/launch.sh --time 3:00:00 --cpus 8 --mem 64G "test/$name" 0 -- bash scripts/repro/t31_t32.sh t32score "$@"
    exit 0 ;;
  --submit-t32stats)
    bash scripts/launch.sh --time 3:00:00 --cpus 4 --mem 48G test/T32_stats 0 -- bash scripts/repro/t31_t32.sh t32stats
    exit 0 ;;
esac

R0="${FF3D_RUN_DIR:?run via scripts/launch.sh}"
fail=0
run() {  # <subdir> <method> <set> <glob> <T> [args...]
  local sub="$1"; shift
  FF3D_RUN_DIR="$R0/$sub" bash scripts/repro/tracks.sh "$@" || { echo "FAILED $sub $2"; fail=1; }
}
pb() { .venv/bin/python -m ff3d.eval.paired_bootstrap "$@" || fail=1; }
case "$1" in
  t31)
    m="$2"; sets="val1000:data/po_long/val_T1000:1000"; [ "$m" = arc ] || sets="$sets val500:data/po_long/val_T500:500"
    .venv/bin/python -m pytest -q tests/test_reanchor.py || exit 1
    for s in $sets; do IFS=: read -r n d T <<< "$s"; g="$d/*.npz"
      case "$m" in
        uq)  run spread reanchor "$n" "$g" "$T" --policy fixed --L 32 --mem 8
             run noreg  reanchor "$n" "$g" "$T" --policy fixed --L 32 --mem 8 --no-register ;;
        uqmem) run spread reanchor "$n" "$g" "$T" --policy fixed --L 32 --mem 8   # addendum B1: E06's memory variants re-run
             run recent reanchor "$n" "$g" "$T" --policy fixed --L 32 --mem 8 --mem-mode recent
             run nomem  reanchor "$n" "$g" "$T" --policy fixed --L 32 --mem 0 ;;
        od)  run spread memwin_opend4rt "$n" "$g" "$T" --L 23 --mem 8
             run noreg  memwin_opend4rt "$n" "$g" "$T" --L 23 --mem 8 --no-register
             run recent memwin_opend4rt "$n" "$g" "$T" --L 23 --mem 8 --mem-mode recent
             run nomem  memwin_opend4rt "$n" "$g" "$T" --L 23 --mem 0 ;;
        arc) run spread memwin_arc4rc "$n" "$g" "$T" --L 16 --mem 8
             run noreg  memwin_arc4rc "$n" "$g" "$T" --L 16 --mem 8 --no-register ;;
      esac
    done
    names=$(for s in $sets; do echo "${s%%:*}"; done)
    for v in noreg recent nomem; do
      [ -d "$R0/$v" ] && pb --a "$R0/$v" --b "$R0/spread" --sets $names --metrics APD EPE Survival --out "$R0/paired_${v}_vs_spread.json"
    done
    [ -d "$R0/recent" ] && pb --a "$R0/recent" --b "$R0/nomem" --sets $names --metrics APD EPE Survival --out "$R0/paired_recent_vs_nomem.json"
    ;;
  t32val)
    g="data/po_long/val_T1000/*.npz"
    run memwin point4d val1000 "$g" 1000 --memwin 39 8
    run chunk  point4d val1000 "$g" 1000
    pb --a "$R0/memwin" --b "$R0/chunk" --sets val1000 --metrics APD EPE Survival --out "$R0/paired_memwin_vs_chunk.json"
    .venv/bin/python - "$R0" <<'PY'
import json, sys, glob
import numpy as np
r = sys.argv[1]
d = json.load(open(f"{r}/paired_memwin_vs_chunk.json"))["sets"]["val1000"]["APD"]
sec = {k: float(np.mean([float(np.load(p)["seconds"]) for p in glob.glob(f"{r}/{k}/pred/val1000/*.npz")])) for k in ("memwin", "chunk")}
out = {"apd_diff_memwin_minus_chunk": d, "seconds_per_clip": sec, "gate": "diff >= -0.012", "gate_pass": d["mean_diff"] >= -0.012}
json.dump(out, open(f"{r}/gate.json", "w"), indent=1); print(json.dumps(out))
PY
    ;;
  t32test)
    shift; export FF3D_SKIP_SCORE=1   # amendment A1: no test metric before the gate has passed
    for n in "$@"; do IFS=: read -r d T <<< "${SETDIR[$n]}"
      X=(--memwin 39 8); [[ $n == adt300 || $n == adtlong* ]] && X+=(--image-hw 518 518)
      run memwin point4d "$n" "$d/*.npz" "$T" "${X[@]}"
    done ;;
  t32score)  # amendment A1: score the test predictions only if the Step-1 gate passed
    grep -q '"gate_pass": true' runs/test/T32_val/gate.json || { echo "T32 gate not passed: no test scoring"; exit 1; }
    MW="$(readlink -f runs)/test"; shift; sets=("$@"); [ ${#sets[@]} -gt 0 ] || sets=("${!SETDIR[@]}")
    for n in "${sets[@]}"; do IFS=: read -r d T <<< "${SETDIR[$n]}"
      a=$(ls -d "$MW"/T32_test_*/memwin 2>/dev/null | while read -r x; do if [ -d "$x/pred/$n" ]; then echo "$x"; fi; done | head -1)
      [ -n "$a" ] || { echo "missing T32 predictions for $n"; fail=1; continue; }
      # complete = every ground-truth sequence has a prediction or was skipped in the log (no frame-0 visible queries)
      miss=$(comm -23 <(ls "$d"/*.npz | xargs -n1 basename | sed 's/\.npz$//' | sort) \
                      <(ls "$a/pred/$n" | sed 's/\.npz$//' | sort) | while read -r q; do
               if ! grep -q "\"seq\": \"$q\", \"skipped\"" "$(dirname "$a")/stdout.log"; then echo "$q"; fi; done)
      [ -z "$miss" ] || { echo "incomplete T32 predictions for $n:" $miss; fail=1; continue; }
      .venv/bin/python -m ff3d.eval.score_tracks --gt "$d/*.npz" --pred "$a/pred/$n" --num-frames "$T" --out "$a/metrics_$n.json" || fail=1
      .venv/bin/python -m ff3d.eval.analyze_tracks --gt "$d/*.npz" --pred "$a/pred/$n" --num-frames "$T" --out "$a/analysis_$n.json" || fail=1
    done ;;
  t32stats)
    MW="$(readlink -f runs)/test"; mkdir -p "$R0/pairs"
    for n in "${!SETDIR[@]}"; do
      a=$(ls -d "$MW"/T32_test_*/memwin 2>/dev/null | while read -r x; do if [ -f "$x/metrics_$n.json" ]; then echo "$x"; fi; done | head -1)
      [ -n "$a" ] || { echo "missing T32 run for $n"; fail=1; continue; }
      for ref in CHUNK UNI48; do
        declare -n M="$ref"; b="${M[$n]:-}"; [ -n "$b" ] || continue
        bd="results/runs/test/$b"; [ -f "$bd/metrics_$n.json" ] || bd="$MW/$b"
        pb --a "$a" --b "$bd" --sets "$n" --metrics APD EPE Survival --out "$R0/pairs/${n}_vs_${ref}.json"
      done
    done
    # Step 2, reported without prediction: hard tracks / BI (T09 protocol) and HOT3D-Long burst metrics (T25 scorer)
    .venv/bin/python -m ff3d.eval.t32_extra --out "$R0/extra" || fail=1 ;;
  *) echo "unknown job $1" >&2; exit 1 ;;
esac
exit $fail
