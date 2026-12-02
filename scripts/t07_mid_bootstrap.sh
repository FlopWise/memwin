#!/usr/bin/env bash
# T07-B: paired bootstrap of the mid-video strategies within each model (PO-1000, DR-late-600, ADT-300).
set -eo pipefail
R=runs/test
OUT=${FF3D_RUN_DIR:?}
run_dir() {  # model strategy set -> run directory holding metrics_<set>.json
  if [ "$1/$2/$3" = uq/whole/po_test1000 ]; then echo $R/T07_B_mid_uq_whole_rerun2; return; fi
  echo "$R/T07_B_mid_$1/$2"
}
for SET in po_test1000 drlate600 adt300; do
  for pair in uq:uniform:whole uq:memwin:whole uq:uniform:memwin od:uniform:memwin; do
    IFS=: read M A B <<< "$pair"
    .venv/bin/python -m ff3d.eval.paired_bootstrap --a "$(run_dir $M $A $SET)" --b "$(run_dir $M $B $SET)" --sets $SET \
      --out "$OUT/${SET}_${M}_${A}_vs_${B}.json" | sed "s/^/$M $A-$B /"
  done
done
