#!/usr/bin/env bash
# T12 statistics (its pre-registration): paired bootstrap (10k, seed 0) of the two new rows against their
# references on each set, and T09 hard-track metrics of the new rows. CPU only.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/server_env.sh
RUN="${FF3D_RUN_DIR:?run via scripts/launch.sh}"; R=results/runs/test
bs() { .venv/bin/python -m ff3d.eval.paired_bootstrap --a "$1" --b "$2" --sets "$3" --out "$RUN/$4_$3.json"; }
for s in po_test500 po_test1000 dr_test300 adt300 pstudio150; do bs runs/test/T12_point4d_uniform48 $R/T01_point4d $s p4d_uni48_vs_official; done
bs runs/test/T12_point4d_uniform48 $R/T02_point4d po_test2000 p4d_uni48_vs_official
bs runs/test/T12_point4d_uniform48 $R/T04_uq/point4d drlate600 p4d_uni48_vs_official
for s in po_test500 po_test1000 po_test2000 dr_test300 adt300 pstudio150; do bs runs/test/T12_od48_uniform48 $R/T03_od_uniform32 $s od48_vs_od32; done
bs runs/test/T12_od48_uniform48 $R/T04_od/uniform32 drlate600 od48_vs_od32
.venv/bin/python -m ff3d.eval.hard_tracks --spec configs/t12_hard_spec.json --out "$RUN"
