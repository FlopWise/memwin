#!/usr/bin/env bash
# T08 validation gate (V1–V4) on the 5 pre-registered ADT-300 sequences, one sequence at a time: download the 4 data
# types (raw on /work/hdd), render the chunk that matches the released clip (all segmentation frames),
# delete the raw sequence, person masks, validate against the released clip.
# Usage (CPU job): bash scripts/data/adt_gate.sh <out_dir>
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/server_env.sh
out="$1"; mkdir -p "$out"
py=envs/adt/.venv/bin/python
cache=data/adt/gate_cache; mkdir -p "$cache"
# v2 sequence : chunk of the released clip (WorldTrack adt_mini file <v1 name>_<chunk>.npz)
for spec in Apartment_release_decoration_seq140_M1292:6 Apartment_release_decoration_seq135_M1292:2 \
            Apartment_release_clean_seq145_M1292:1 Apartment_release_clean_seq147_M1292:7 \
            Apartment_release_decoration_skeleton_seq138_M1292:0; do
  s=${spec%%:*}; k=${spec##*:}; v1=${s%_M1292}
  c="$cache/${v1}_$k.npz"
  if [[ ! -f "$c" ]]; then
    $py scripts/data/adt_fetch.py --sequences "$s"
    $py scripts/data/make_adt_long.py render --seq-dir "data/raw/adt/$s" --out "$c" --chunk "$k" --seg all
    rm -rf "data/raw/adt/$s" "data/raw/adt/_incoming/$s"
  fi
  [[ -f "$cache/${v1}_${k}_person.npz" ]] || .venv/bin/python scripts/data/adt_person_masks.py --cache "$c" --out "$cache/${v1}_${k}_person.npz"
  $py scripts/data/make_adt_long.py validate --cache "$c" --released "data/worldtrack/worldtrack_release/adt_mini/${v1}_$k.npz" \
    --person "$cache/${v1}_${k}_person.npz" --out "$out/validate_${v1}_$k.json"
done
