#!/usr/bin/env bash
# T08: person masks on the GPU (CPU masks of 2000-frame caches thrash: 18 processes x 484 threads on 144 cores).
# First recompute the 5 gate clips' masks on the GPU and compare with their CPU masks (pass: pixel agreement >= 99.9 %
# on each clip; otherwise stop); then masks for the ADT-long caches that have none, then the clip build.
# Usage (1-GPU job): bash scripts/data/adt_masks_gpu.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/server_env.sh
umask 077
export OMP_NUM_THREADS=8
out="${FF3D_RUN_DIR:-/tmp}"
for c in data/adt/gate_cache/*_[0-9].npz; do
  .venv/bin/python scripts/data/adt_person_masks.py --device cuda --batch 16 --threads 8 --cache "$c" --out "$out/gpu_$(basename "${c%.npz}")_person.npz"
done
.venv/bin/python - "$out" <<'PY'
import glob, json, sys, numpy as np
out, res, ok = sys.argv[1], {}, True
for g in sorted(glob.glob(f"{out}/gpu_*_person.npz")):
    name = g.split("/gpu_")[1]
    a, b = np.load(g)["person"], np.load(f"data/adt/gate_cache/{name}")["person"]
    agree = float((a == b).mean())
    res[name] = {"pixel_agreement": agree, "person_cpu": float(b.mean()), "person_gpu": float(a.mean())}
    ok &= agree >= 0.999
json.dump({"pass": bool(ok), "clips": res}, open(f"{out}/gpu_vs_cpu_masks.json", "w"), indent=1)
print(json.dumps(res, indent=1), "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
rm -f "$out"/gpu_*_person.npz
for c in data/adt/long_cache/*.npz; do
  [[ "$c" == *_person.npz || "$c" == *.tmp.npz ]] && continue
  [[ -f "${c%.npz}_person.npz" ]] || .venv/bin/python scripts/data/adt_person_masks.py --device cuda --batch 16 --threads 8 --cache "$c" --out "${c%.npz}_person.npz"
done
MASK_JOBS=1 bash scripts/data/adt_long_build.sh
