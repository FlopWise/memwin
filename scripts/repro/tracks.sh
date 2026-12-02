#!/usr/bin/env bash
# Run one method on one set of TAPVid-format sequences at a given clip length, then score and analyse.
# Usage (via scripts/launch.sh with a GPU): bash scripts/repro/tracks.sh <method> <set_name> '<npz glob>' <num_frames> [extra runner args]
#   methods: point4d | opend4rt32 | opend4rt48 | uniquery4r | arc4rc | memwin_arc4rc | reanchor (ours; pass --policy/--L/--tau)
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/server_env.sh
method="$1"; set_name="$2"; glob="$3"; T="$4"; shift 4
RUN="${FF3D_RUN_DIR:?run via scripts/launch.sh}"
pred="$RUN/pred/$set_name"
case "$method" in
  point4d)    third_party/point4d/.venv/bin/python -m ff3d.baselines.point4d_runner --inputs "$glob" --num-frames "$T" --out "$pred" "$@" ;;
  opend4rt32) third_party/opend4rt/.venv/bin/python -m ff3d.baselines.opend4rt_runner --ckpt-dir "$FF3D_CKPT/opend4rt/OpenD4RT_32CLIP_9Dataset_NoAUG" --inputs "$glob" --num-frames "$T" --out "$pred" "$@" ;;
  opend4rt48) third_party/opend4rt/.venv/bin/python -m ff3d.baselines.opend4rt_runner --ckpt-dir "$FF3D_CKPT/opend4rt/OpenD4RT_48CLIP_9Mix_NoCropAUG" --inputs "$glob" --num-frames "$T" --out "$pred" "$@" ;;
  uniquery4r) third_party/uniquery4r/.venv/bin/python -m ff3d.baselines.uniquery4r_runner --inputs "$glob" --num-frames "$T" --out "$pred" "$@" ;;
  reanchor)   third_party/uniquery4r/.venv/bin/python -m ff3d.methods.run_reanchor --inputs "$glob" --num-frames "$T" --out "$pred" "$@" ;;
  arc4rc)     third_party/arc4rc/.venv/bin/python -m ff3d.baselines.arc4rc_runner --inputs "$glob" --num-frames "$T" --out "$pred" "$@" ;;
  spatracker2) third_party/spatracker2/.venv/bin/python -m ff3d.baselines.spatracker2_runner --inputs "$glob" --num-frames "$T" --out "$pred" "$@" ;;
  memwin_arc4rc) third_party/arc4rc/.venv/bin/python -m ff3d.methods.run_reanchor --backbone arc4rc --policy fixed --inputs "$glob" --num-frames "$T" --out "$pred" "$@" ;;
  memwin_opend4rt) third_party/opend4rt/.venv/bin/python -m ff3d.methods.run_reanchor --backbone opend4rt --policy fixed --inputs "$glob" --num-frames "$T" --out "$pred" "$@" ;;
  *) echo "unknown method $method" >&2; exit 1 ;;
esac
if [ "${FF3D_SKIP_SCORE:-0}" = 1 ]; then echo "scoring skipped (FF3D_SKIP_SCORE=1): $set_name"; exit 0; fi
.venv/bin/python -m ff3d.eval.score_tracks --gt "$glob" --pred "$pred" --num-frames "$T" --out "$RUN/metrics_$set_name.json"
.venv/bin/python -m ff3d.eval.analyze_tracks --gt "$glob" --pred "$pred" --num-frames "$T" --out "$RUN/analysis_$set_name.json"
