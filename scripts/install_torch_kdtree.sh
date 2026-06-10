#!/usr/bin/env bash
# Build and install torch_kdtree for CoMaR (g3D-LF).
#
# PyTorch in env.yml is 1.13.1+cu117, so this script uses CUDA 11.7 toolchains
# and GCC 11. System CUDA 13 / GCC 12 will cause build failures.
#
# Usage:
#   bash scripts/install_torch_kdtree.sh [conda_env_name] [torch_kdtree_dir]
#
# Example:
#   git clone https://github.com/thomgrand/torch_kdtree ~/torch_kdtree
#   cd ~/torch_kdtree && git submodule init && git submodule update
#   bash /path/to/CoMaR/scripts/install_torch_kdtree.sh g3d ~/torch_kdtree

set -eo pipefail

ENV_NAME="${1:-g3d}"
TORCH_KDTREE_DIR="${2:-${HOME}/torch_kdtree}"

if ! command -v conda >/dev/null 2>&1; then
  echo "Error: conda not found." >&2
  exit 1
fi

if [[ ! -f "${TORCH_KDTREE_DIR}/setup.py" ]]; then
  echo "Error: torch_kdtree not found at ${TORCH_KDTREE_DIR}" >&2
  echo "Clone it first:" >&2
  echo "  git clone https://github.com/thomgrand/torch_kdtree ${TORCH_KDTREE_DIR}" >&2
  echo "  cd ${TORCH_KDTREE_DIR} && git submodule init && git submodule update" >&2
  exit 1
fi

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"

echo "==> Installing CUDA 11.7 build tools into conda env (if missing)..."
conda install -y -c nvidia/label/cuda-11.7.0 cuda-nvcc cuda-cudart-dev cuda-nvrtc-dev
conda install -y -c conda-forge "cmake>=3.18" ninja

export CUDA_HOME="${CONDA_PREFIX}"
export CC=/usr/bin/gcc-11
export CXX=/usr/bin/g++-11
export CUDAHOSTCXX=/usr/bin/g++-11
export CPLUS_INCLUDE_PATH="${CONDA_PREFIX}/include"
unset CPATH C_INCLUDE_PATH

# CUDA 11.7 does not support sm_89/sm_90. Default to A100 (sm_80).
if [[ -z "${TORCH_KDTREE_CUDA_ARCH:-}" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')"
  case "${CAP}" in
    8.0) TORCH_KDTREE_CUDA_ARCH="80-real" ;;
    8.6) TORCH_KDTREE_CUDA_ARCH="86-real" ;;
    7.5) TORCH_KDTREE_CUDA_ARCH="75-real" ;;
    *) TORCH_KDTREE_CUDA_ARCH="80-real" ;;
  esac
fi
TORCH_KDTREE_CUDA_ARCH="${TORCH_KDTREE_CUDA_ARCH:-80-real}"
export TORCH_KDTREE_CUDA_ARCH

echo "==> Building torch_kdtree with CUDA ${CUDA_HOME}, ${CC}, arch=${TORCH_KDTREE_CUDA_ARCH}..."
cd "${TORCH_KDTREE_DIR}"
rm -rf build

# Skip optional C++ test binary; pip install only needs the torch_knn extension.
python - <<'PY'
from pathlib import Path

setup_path = Path("setup.py")
text = setup_path.read_text()
import os
arch = os.environ["TORCH_KDTREE_CUDA_ARCH"]

if "-DBUILD_TEST=OFF" not in text:
    needle = '            "-DPIP_BUILD=ON", #To activate setuptools specific CMake commands\n        ]'
    replacement = (
        '            "-DPIP_BUILD=ON", #To activate setuptools specific CMake commands\n'
        '            "-DBUILD_TEST=OFF",\n'
        '        ]'
    )
    if needle not in text:
        raise SystemExit("Could not patch setup.py; repository layout may have changed.")
    text = text.replace(needle, replacement, 1)

arch_flag = f'-DCUDA_ARCH_LIST={arch}'
if arch_flag not in text:
    needle = '            "-DBUILD_TEST=OFF",\n        ]'
    if needle not in text:
        needle = '            "-DPIP_BUILD=ON", #To activate setuptools specific CMake commands\n        ]'
        replacement = (
            '            "-DPIP_BUILD=ON", #To activate setuptools specific CMake commands\n'
            f'            "{arch_flag}",\n'
            '        ]'
        )
    else:
        replacement = (
            '            "-DBUILD_TEST=OFF",\n'
            f'            "{arch_flag}",\n'
            '        ]'
        )
    if needle not in text:
        raise SystemExit("Could not patch CUDA_ARCH_LIST into setup.py")
    text = text.replace(needle, replacement, 1)

setup_path.write_text(text)
print(f"Patched setup.py (BUILD_TEST=OFF, CUDA_ARCH_LIST={arch})")
PY

pip install . --no-build-isolation

python - <<'PY'
import torch_kdtree
print("torch_kdtree OK")
PY

echo "Done. torch_kdtree installed in conda env '${ENV_NAME}'."
