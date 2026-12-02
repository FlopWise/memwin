#!/usr/bin/env bash
# Create the work directory and link data/, checkpoints/, third_party/, runs/ and .venv into the checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
mkdir -p "$FF3D_WORK"/{data,checkpoints,third_party,runs,envs/main}
for d in data checkpoints third_party runs; do [ -e "$d" ] || ln -s "$FF3D_WORK/$d" "$d"; done
[ -e .venv ] || ln -s "$FF3D_WORK/envs/main" .venv
echo "work directory: $FF3D_WORK"
