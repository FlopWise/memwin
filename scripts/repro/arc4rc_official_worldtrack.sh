#!/usr/bin/env bash
# T10 step 1: 4RC's own sparse-tracking evaluator (eval/track/eval_point_track.sh settings: 64 frames, size 512,
# sim3 alignment, seed 42) on the four WorldTrack subsets; compared with the 4RC paper's Table 1b.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/server_env.sh
RUN="${FF3D_RUN_DIR:?run via scripts/launch.sh}"
WT="$FF3D_DATA/worldtrack/worldtrack_release"
cd third_party/arc4rc
for data in pstudio_mini po_mini adt_mini ds_mini; do
  .venv/bin/python eval/track/launch.py --checkpoint_dir=Luo-Yihang/4RC --output_dir="$RUN/official/$data" \
    --data_type="$data" --data_root="$WT" --num_frames=64 --pose_eval_stride=1 --size=512 --patch_size=14 \
    --model_type=4rc --align=sim3 --seed=42
done
grep -H -A3 "Threshold-based" "$RUN"/official/*/track_eval_*.txt
