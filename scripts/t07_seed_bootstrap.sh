#!/usr/bin/env bash
# T07-C: paired bootstrap of every within-model strategy pair for query-sampling seeds 0, 1, 2 (PO-1000, DR-late-600).
set -eo pipefail
R=runs/test
OUT=${FF3D_RUN_DIR:?}
run_dir() {  # seed model strategy set -> run directory holding metrics_<set>.json
  local S=$1 M=$2 ST=$3 SET=$4
  if [ "$S" = 0 ]; then
    if [ "$SET" = drlate600 ]; then echo "$R/T04_$M/$ST"; return; fi
    case "$M/$ST" in uq/whole) echo $R/T01_uq_whole;; uq/memwin) echo $R/T01_uq_memwin;; uq/uniform64) echo $R/T05_uq_uniform64;;
      od/official) echo $R/T01_od_official;; od/memwin) echo $R/T01_od_memwin;; od/uniform32) echo $R/T03_od_uniform32;; esac
    return
  fi
  if [ "$S" = 2 ] && [ "$M/$ST" = uq/whole ] && [ "$SET" = po_test1000 ]; then echo $R/T07_C_seed2_whole_rerun; return; fi
  echo "$R/T07_C_seeds_$M/seed$S/$ST"
}
for S in 0 1 2; do for SET in po_test1000 drlate600; do
  for pair in uq:memwin:whole uq:uniform64:whole uq:uniform64:memwin od:memwin:official od:uniform32:official od:uniform32:memwin; do
    IFS=: read M A B <<< "$pair"
    .venv/bin/python -m ff3d.eval.paired_bootstrap --a "$(run_dir $S $M $A $SET)" --b "$(run_dir $S $M $B $SET)" --sets $SET \
      --out "$OUT/seed${S}_${SET}_${M}_${A}_vs_${B}.json" | sed "s/^/seed$S $M $A-$B /"
  done
done; done
