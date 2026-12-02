#!/usr/bin/env bash
# T08: person masks and ADT-long-1000/2000 clips from the selected render caches, with the settings the gate adopted
# (delta = 5 cm, person masks, default pose, raw device-camera transform; its pre-registration, gate result).
# Masks (CPU, same model and code as the gate) run MASK_JOBS sequences in parallel; clips are then built one by one.
# Usage (CPU job): bash scripts/data/adt_long_build.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/server_env.sh
umask 077   # ADT-derived files stay owner-only (licence: no distribution)
jobs="${MASK_JOBS:-8}"; threads=$(( ${SLURM_CPUS_PER_TASK:-16} / jobs )); (( threads >= 1 )) || threads=1
ls data/adt/long_cache/*.npz | grep -v -e '_person.npz$' -e '.tmp.npz$' | while read -r c; do [[ -f "${c%.npz}_person.npz" ]] || echo "$c"; done |
  xargs -r -P "$jobs" -I{} sh -c '.venv/bin/python scripts/data/adt_person_masks.py --cache "$1" --out "${1%.npz}_person.npz" --threads '"$threads" _ {}
for c in data/adt/long_cache/*.npz; do
  [[ "$c" == *_person.npz || "$c" == *.tmp.npz ]] && continue
  n=$(basename "$c")
  [[ -f "data/adt_long/T1000/$n" && -f "data/adt_long/T2000/$n" ]] && continue
  envs/adt/.venv/bin/python scripts/data/make_adt_long.py build --cache "$c" --out-dir data/adt_long --lengths 1000 2000 \
    --delta 0.05 --person "${c%.npz}_person.npz"
done
for T in 1000 2000; do echo "ADT-long-$T: $(ls data/adt_long/T$T | grep -c npz) clips"; done
du -sh data/adt_long data/adt/long_cache
