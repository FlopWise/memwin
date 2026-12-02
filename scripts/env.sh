# Machine settings, sourced by scripts/server_env.sh. FF3D_WORK holds everything large (data, checkpoints,
# third-party code, virtual environments, runs); scripts/setup_dirs.sh links it into the checkout.
FF3D_HOST="${FF3D_HOST:-local}"
FF3D_WORK="${FF3D_WORK:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/work}"
# Optional: cap PyTorch's allocator on GPU 0 (MiB). The paper's runs used 97871 MiB so that out-of-memory outcomes are the
# same on every GPU type; unset to use the whole GPU.
export FF3D_GPU_MEM_CAP_MIB="${FF3D_GPU_MEM_CAP_MIB:-97871}"
export FF3D_HOST
