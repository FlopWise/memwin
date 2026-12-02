#!/usr/bin/env bash
# T10 step 1 (its pre-registration): weights hash, memory vs clip length on one PO-val clip, 4RC's own evaluator on
# WorldTrack-64, our runner + scorer on WorldTrack-64.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/server_env.sh
RUN="${FF3D_RUN_DIR:?run via scripts/launch.sh}"
PY=third_party/arc4rc/.venv/bin/python
$PY -c "from arc.models.arc.arc import Arc; m = Arc.from_pretrained('Luo-Yihang/4RC'); print('4RC params', sum(p.numel() for p in m.parameters()))"
find -L checkpoints/hf -name "*.safetensors" -path "*4RC*" -exec sha256sum {} \; | tee "$RUN/weights_sha256.txt"
clip="data/po_long/valA_T1000/ani10_new_f.npz"
for T in 64 128 256 500 1000; do
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -m ff3d.baselines.arc4rc_runner --inputs "$clip" --num-frames $T \
    --out "$RUN/probe/T$T" | tee -a "$RUN/probe.jsonl"
done
FF3D_RUN_DIR="$RUN" bash scripts/repro/arc4rc_official_worldtrack.sh
FF3D_RUN_DIR="$RUN/ours" bash scripts/repro/worldtrack.sh arc4rc 64
