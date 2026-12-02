#!/usr/bin/env bash
# Run one baseline on all WorldTrack subsets (64 frames) and score with ff3d.
# Usage (via scripts/launch.sh, GPU assigned): bash scripts/repro/worldtrack.sh <point4d|opend4rt32|opend4rt48|uniquery4r|arc4rc> <num_frames> [extra runner args]
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/server_env.sh
method="$1"; T="$2"; shift 2  # remaining args go to the runner
WT="$FF3D_DATA/worldtrack/worldtrack_release"
RUN="${FF3D_RUN_DIR:?run via scripts/launch.sh}"
for subset in adt_mini po_mini pstudio_mini ds_mini; do
  case "$method" in
    point4d)    third_party/point4d/.venv/bin/python -m ff3d.baselines.point4d_runner --inputs "$WT/$subset/*.npz" --num-frames "$T" --out "$RUN/pred/$subset" "$@" ;;
    opend4rt32) third_party/opend4rt/.venv/bin/python -m ff3d.baselines.opend4rt_runner --ckpt-dir "$FF3D_CKPT/opend4rt/OpenD4RT_32CLIP_9Dataset_NoAUG" --inputs "$WT/$subset/*.npz" --num-frames "$T" --out "$RUN/pred/$subset" "$@" ;;
    opend4rt48) third_party/opend4rt/.venv/bin/python -m ff3d.baselines.opend4rt_runner --ckpt-dir "$FF3D_CKPT/opend4rt/OpenD4RT_48CLIP_9Mix_NoCropAUG" --inputs "$WT/$subset/*.npz" --num-frames "$T" --out "$RUN/pred/$subset" "$@" ;;
    uniquery4r) third_party/uniquery4r/.venv/bin/python -m ff3d.baselines.uniquery4r_runner --inputs "$WT/$subset/*.npz" --num-frames "$T" --out "$RUN/pred/$subset" "$@" ;;
    arc4rc)     third_party/arc4rc/.venv/bin/python -m ff3d.baselines.arc4rc_runner --inputs "$WT/$subset/*.npz" --num-frames "$T" --out "$RUN/pred/$subset" "$@" ;;
    spatracker2) third_party/spatracker2/.venv/bin/python -m ff3d.baselines.spatracker2_runner --inputs "$WT/$subset/*.npz" --num-frames "$T" --out "$RUN/pred/$subset" "$@" ;;
    *) echo "unknown method $method" >&2; exit 1 ;;
  esac
  .venv/bin/python -m ff3d.eval.score_tracks --gt "$WT/$subset/*.npz" --pred "$RUN/pred/$subset" --num-frames "$T" --out "$RUN/metrics_$subset.json"
done
