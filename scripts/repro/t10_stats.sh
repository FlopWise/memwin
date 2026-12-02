#!/usr/bin/env bash
# T10 step 3 analyses (its pre-registration): paired bootstrap (10k, seed 0, over sequences) for P25 / P26 and the
# secondary count, T09 hard-track metrics (configs/t10_hard_spec.json). P27 is read from the metrics files. CPU only.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/server_env.sh
RUN="${FF3D_RUN_DIR:?run via scripts/launch.sh}"; U=runs/test/T10_4rc_uniform; M=runs/test/T10_4rc_memwin
bs() { .venv/bin/python -m ff3d.eval.paired_bootstrap --a "$1" --b "$2" --sets $3 --out "$RUN/$4.json"; }
bs $U $M "drlate600 po_test500 po_test1000 po_test2000 dr_test300 adt300 pstudio150 adtlong1000 adtlong2000" uniform_vs_memwin
bs $U runs/test/T10_4rc_whole_a "drlate600 po_test500 dr_test300" uniform_vs_whole_a
bs $U runs/test/T10_4rc_whole_b "adt300 pstudio150" uniform_vs_whole_b
bs $M runs/test/T10_4rc_whole_a "drlate600 po_test500 dr_test300" memwin_vs_whole_a
bs $M runs/test/T10_4rc_whole_b "adt300 pstudio150" memwin_vs_whole_b
.venv/bin/python -m ff3d.eval.hard_tracks --spec configs/t10_hard_spec.json --out "$RUN"
