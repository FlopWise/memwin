# Sourced before any run. FF3D_ROOT is this checkout; data/, checkpoints/, third_party/, runs/ and .venv are links
# into FF3D_WORK (scripts/setup_dirs.sh).
FF3D_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export FF3D_ROOT
source "$FF3D_ROOT/scripts/env.sh"
export FF3D_WORK
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
export HF_HOME="$FF3D_ROOT/checkpoints/hf"
export TORCH_HOME="$FF3D_ROOT/checkpoints/torch"
export UV_CACHE_DIR="$FF3D_WORK/cache/uv"
export UV_PYTHON_INSTALL_DIR="$FF3D_WORK/python"
export UV_PYTHON_PREFERENCE=only-managed
export UV_PROJECT_ENVIRONMENT="$FF3D_WORK/envs/main"
export PIP_CACHE_DIR="$FF3D_WORK/cache/pip"
export TMPDIR="$FF3D_WORK/tmp"; mkdir -p "$TMPDIR"
export FF3D_DATA="$FF3D_ROOT/data"
export FF3D_CKPT="$FF3D_ROOT/checkpoints"
export PYTHONUNBUFFERED=1
