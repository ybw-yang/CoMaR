#!/usr/bin/env bash
# Build and install tinycudann for CoMaR (g3D-LF).
#
# Requires PyTorch 1.13.1+cu117 from env.yml and CUDA 11.7 nvcc in the conda env.
# Use GCC 11 as the CUDA host compiler. Limit parallel jobs to reduce OOM risk.
#
# Usage:
#   bash scripts/install_tinycudann.sh [conda_env_name]
#
# Example:
#   bash /path/to/CoMaR/scripts/install_tinycudann.sh g3d

set -eo pipefail

ENV_NAME="${1:-g3d}"
TINYCUDANN_REPO="${TINYCUDANN_REPO:-git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch}"
MAX_JOBS="${MAX_JOBS:-2}"

if ! command -v conda >/dev/null 2>&1; then
  echo "Error: conda not found." >&2
  exit 1
fi

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"

echo "==> Ensuring CUDA 11.7 build tools are available..."
conda install -y -c nvidia/label/cuda-11.7.0 cuda-nvcc cuda-cudart-dev cuda-nvrtc-dev
conda install -y -c conda-forge ninja

export CUDA_HOME="${CONDA_PREFIX}"
export PATH="${CONDA_PREFIX}/bin:${PATH}"
export CC=/usr/bin/gcc-11
export CXX=/usr/bin/g++-11
export CUDAHOSTCXX=/usr/bin/g++-11
export MAX_JOBS="${MAX_JOBS}"
unset CPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH

# Default to A100 (sm_80). Override for other GPUs, e.g. TCNN_CUDA_ARCHITECTURES=86.
if [[ -z "${TCNN_CUDA_ARCHITECTURES:-}" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')"
  case "${CAP}" in
    8.0) TCNN_CUDA_ARCHITECTURES=80 ;;
    8.6) TCNN_CUDA_ARCHITECTURES=86 ;;
    7.5) TCNN_CUDA_ARCHITECTURES=75 ;;
    *) TCNN_CUDA_ARCHITECTURES=80 ;;
  esac
fi
export TCNN_CUDA_ARCHITECTURES="${TCNN_CUDA_ARCHITECTURES:-80}"

echo "==> Building tinycudann (CUDA_HOME=${CUDA_HOME}, arch=${TCNN_CUDA_ARCHITECTURES}, MAX_JOBS=${MAX_JOBS})..."
pip install --no-build-isolation "${TINYCUDANN_REPO}"

python - <<'PY'
import importlib.util
if importlib.util.find_spec("tinycudann") is None:
    raise SystemExit("tinycudann import failed: package not installed")
print("tinycudann package installed")
PY

echo "Done. tinycudann installed in conda env '${ENV_NAME}'."
