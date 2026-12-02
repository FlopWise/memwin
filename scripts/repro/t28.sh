#!/usr/bin/env bash
# T28 (its pre-registration): CPU analysis of saved HOT3D-Long predictions.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/server_env.sh
.venv/bin/python -m ff3d.eval.t28 --out "${FF3D_RUN_DIR:?run via scripts/launch.sh}"
