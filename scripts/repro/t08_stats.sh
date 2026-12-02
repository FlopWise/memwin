#!/usr/bin/env bash
# T08 analyses (its pre-registration): paired bootstrap (10k, seed 0, over the 20 clips) for P15 / P16, fine
# metrics, C2 difficulty bins, T09 hard-track protocol (P21 / P22). P18 is read from the metrics files. CPU only.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/server_env.sh
RUN="${FF3D_RUN_DIR:?run via scripts/launch.sh}"; U=runs/test/T08_uq; O=runs/test/T08_od; A=runs/test/T08_od_official/od_official
S="adtlong1000 adtlong2000"
bs() { .venv/bin/python -m ff3d.eval.paired_bootstrap --a "$1" --b "$2" --sets $S --out "$RUN/$3.json"; }
bs $U/uq_uniform64 $U/uq_memwin uq_uniform64_vs_memwin
bs $O/od_uniform32 $O/od_memwin od_uniform32_vs_memwin
bs $O/od_uniform32 $A od_uniform32_vs_anchor
bs $O/od_memwin $A od_memwin_vs_anchor
.venv/bin/python -m ff3d.eval.fine_metrics --spec configs/t08_fine_spec.json --out "$RUN/fine"
.venv/bin/python -m ff3d.eval.difficulty_strat --spec configs/t08_difficulty_spec.json --out "$RUN/difficulty.json"
.venv/bin/python -m ff3d.eval.hard_tracks --spec configs/t08_hard_spec.json --out "$RUN"
