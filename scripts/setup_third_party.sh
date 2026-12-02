#!/usr/bin/env bash
# Clone baselines at pinned commits into third_party/<name> and give each its own uv venv
# (baselines pin conflicting torch versions). Our metric code never runs inside these venvs:
# each baseline writes predictions to disk and ff3d scores them in the main env.
# Usage (server): bash scripts/setup_third_party.sh <name> [...]
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh

declare -A REPO=(
  [point4d]=point-4d/Point4D
  [opend4rt]=Lijiaxin0111/Open-d4rt
  [uniquery4r]=KosmoResearch/UniQuery4R
  [vggt_omega]=facebookresearch/vggt-omega
  [da3]=ByteDance-Seed/Depth-Anything-3
  [vggt]=facebookresearch/vggt
  [pi3]=yyfz/Pi3
  [spatracker2]=henry123-boy/SpaTrackerV2
  [trackeverything]=ayushjain1144/trackeverything
  [arc4rc]=Luo-Yihang/4RC   # official repo (FlowerBranch/4RC is a later fork)
)
declare -A COMMIT=(  # pinned 2026-10-05
  [point4d]=4da8153711a4d37afbdea9cdc789db20ac9d3f4a
  [opend4rt]=403290a6e7ea6262a1f20f8c02d5461cd7b6c9b3
  [uniquery4r]=95119742e61c64c27b09349035019c8cd7b41e62
  [vggt_omega]=48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6
  [da3]=3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
  [vggt]=a288dd0f14786c93483e45524328726ab7b1b4ce
  [pi3]=9fa3ddb3f8d53041f8b2738df404f62223bbaa7b
  [spatracker2]=7e12274c52077860cebfe007a6290777db43b63c
  [trackeverything]=5ac9cfe49f34792e82b8f60fe02682b8d45f1008
  [arc4rc]=a08ca0a5394c7c5f6a2a3423223cb98f85f84e6a   # pinned 2026-10-20 (head of main)
)
# torch version per baseline, from the cu126 index (runs on the 580 driver). On aarch64 (the GPU cluster GH200) the cu126 index
# has no torch 2.7.1 wheel, so baselines on 2.7.1 take the same version from the cu128 index (torch 2.6.0 stays cu126).
declare -A TORCH=(
  [point4d]="torch==2.6.0 torchvision==0.21.0"
  [opend4rt]="torch==2.6.0 torchvision==0.21.0"
  [uniquery4r]="torch==2.7.1 torchvision==0.22.1"
  [vggt_omega]="torch==2.7.1 torchvision==0.22.1"
  [da3]="torch==2.7.1 torchvision==0.22.1"
  [vggt]="torch==2.7.1 torchvision==0.22.1"
  [pi3]="torch==2.7.1 torchvision==0.22.1"
  [spatracker2]="torch==2.7.1 torchvision==0.22.1"
  [trackeverything]="torch==2.7.1 torchvision==0.22.1"
  [arc4rc]="torch==2.8.0 torchvision==0.23.0"   # README: torch 2.8.0
)

# Fixes to upstream requirement pins that cannot be resolved (sed expressions on requirements.txt).
declare -A REQ_FIX=(
  [point4d]='s/opencv-python==4.10.0.86/opencv-python==4.10.0.84/'  # 4.10.0.86 was never published on PyPI
  # DA3: drop packages only needed for training/serving (unpinned xformers would replace torch). The inference API
  # imports moviepy.editor (removed in moviepy 2) and pycolmap at module level, so those stay, moviepy pinned < 2.
  [da3]='/^\s*\(xformers\|open3d\|fastapi\|uvicorn\|pre-commit\|pillow_heif\|e3nn\)\b/d; s/^moviepy$/moviepy<2/'
  # 4RC: drop training / demo / logging packages (deepspeed and open3d do not install on aarch64; inference imports none)
  [arc4rc]='/^\s*\(deepspeed\|gradio\|wandb\|viser\|jupyterlab\|pre-commit\|nvitop\|hydra-optuna-sweeper\|open3d\)\b/d'
  # SpaTrackerV2 on aarch64: decord -> decord2 (same `decord` module, has aarch64 wheels); xformers (optional in the code,
  # x86-only pin), gradio and ray (demo only) dropped; pycolmap 3.11.1 / pyceres 2.4 from scripts/build_pycolmap.sh
  [spatracker2]='s/^decord$/decord2/; /^\s*\(xformers\|gradio\|ray\)\b/d'
)
# Packages imported by a baseline but missing from its declared dependencies.
declare -A EXTRA_PIP=(
  [da3]="addict"  # imported by depth_anything_3/model/da3.py, not listed in DA3's pyproject or requirements
  [arc4rc]="transformers scikit-learn numpy-quaternion omegaconf huggingface_hub safetensors addict"  # imported by arc/, not listed
)
# Extra editable installs (no deps) per baseline: DA3 is evaluated with VGGT-Omega's evaluator.
declare -A EXTRA_EDITABLE=(
  [da3]=third_party/vggt_omega
)

clone() {
  local name="$1" dir="third_party/$1"
  if [[ ! -d "$dir/.git" ]]; then
    for i in 1 2 3 4 5; do
      timeout 300 git -c http.lowSpeedLimit=1000 -c http.lowSpeedTime=20 clone -q "https://github.com/${REPO[$name]}.git" "$dir" && break
      rm -rf "$dir"; sleep 5
    done
  fi
  git -C "$dir" fetch -q origin "${COMMIT[$name]}" 2>/dev/null || true
  # Reset tracked files to the pinned commit (untracked .venv is kept), then apply our patches.
  git -C "$dir" checkout -q -f "${COMMIT[$name]}"
  git -C "$dir" reset -q --hard "${COMMIT[$name]}"
  for p in patches/$name/*.patch; do [[ -e "$p" ]] && git -C "$dir" apply "$PWD/$p"; done
  echo "$name @ $(git -C "$dir" rev-parse --short HEAD)"
}

venv() {
  local name="$1" dir="third_party/$1"
  # Recreate venvs whose interpreter is not uv-managed under FF3D_WORK (e.g. copied from another machine).
  if [[ -x "$dir/.venv/bin/python" && "$(readlink -f "$dir/.venv/bin/python")" != "$UV_PYTHON_INSTALL_DIR"/* ]]; then rm -rf "$dir/.venv"; fi
  [[ -x "$dir/.venv/bin/python" ]] || uv venv -q --python 3.11 "$dir/.venv"
  local py="$dir/.venv/bin/python"
  local cu=cu126
  # aarch64 CUDA wheels exist only on these indexes; on Blackwell GPUs (sm_100; set FF3D_BLACKWELL=1) the cu126
  # builds have no kernels, so they take the same builds
  if [[ "$(uname -m)" == aarch64 || "${FF3D_BLACKWELL:-0}" == 1 ]]; then
    case "${TORCH[$name]}" in *2.7.1*) cu=cu128 ;; *2.8.0*) cu=cu129 ;; esac
  fi
  # uv gives --extra-index-url priority over --index-url, so the PyTorch index goes in --extra-index-url. (Until
  # 2026-10-17 the order was reversed and x86 torch came from PyPI's default CUDA build; on aarch64 PyPI is CPU-only.)
  uv pip install -q --python "$py" --index-url https://pypi.org/simple --extra-index-url "https://download.pytorch.org/whl/$cu" ${TORCH[$name]}
  "$py" -c "import torch, sys; sys.exit(torch.version.cuda is None)" || { echo "$name: CPU-only torch installed" >&2; exit 1; }
  if [[ -f "$dir/requirements.txt" ]]; then
    # torch lines are already satisfied above; drop them so pip does not re-resolve torch.
    grep -viE '^\s*(--extra-index-url|torch(vision)?\b)' "$dir/requirements.txt" | sed -e "${REQ_FIX[$name]:-}" > "$dir/.req.notorch.txt"
    # locally built wheels (scripts/build_pycolmap.sh: pycolmap 3.11.1 has no aarch64 wheel on PyPI)
    mkdir -p "$FF3D_WORK/opt/wheels"
    uv pip install -q --python "$py" --find-links "$FF3D_WORK/opt/wheels" -r "$dir/.req.notorch.txt"
  fi
  if [[ -f "$dir/pyproject.toml" || -f "$dir/setup.py" ]]; then
    uv pip install -q --python "$py" --no-deps -e "$dir"
  fi
  [[ -f "$dir/eval/requirements.txt" ]] && uv pip install -q --python "$py" -r "$dir/eval/requirements.txt"
  if [[ -n "${EXTRA_EDITABLE[$name]:-}" ]]; then
    uv pip install -q --python "$py" --no-deps -e "${EXTRA_EDITABLE[$name]}"
    uv pip install -q --python "$py" -r "${EXTRA_EDITABLE[$name]}/eval/requirements.txt"
  fi
  [[ -n "${EXTRA_PIP[$name]:-}" ]] && uv pip install -q --python "$py" ${EXTRA_PIP[$name]}
  uv pip install -q --python "$py" huggingface_hub numpy scipy
  "$py" -c "import torch; print('$name torch', torch.__version__, torch.cuda.is_available())"
}

for name in "$@"; do
  clone "$name"
  venv "$name"
done
