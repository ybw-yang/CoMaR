#!/usr/bin/env bash
# Install Habitat Simulator + Habitat Lab for CoMaR / VLN-CE (v0.1.7).
#
# habitat-sim is not available on PyPI for 0.1.7, so it is installed separately
# from conda after creating the base environment with env.yml.
#
# Usage:
#   bash scripts/install_habitat.sh [conda_env_name]
#
# Example:
#   conda env create -f env.yml -n g3d
#   bash scripts/install_habitat.sh g3d

set -eo pipefail

ENV_NAME="${1:-g3d}"
HABITAT_SIM_VERSION="${HABITAT_SIM_VERSION:-0.1.7}"
HABITAT_LAB_TAG="${HABITAT_LAB_TAG:-v0.1.7}"
INSTALL_DIR="${INSTALL_DIR:-${HOME}/.local/src/habitat-lab-${HABITAT_LAB_TAG}}"

if ! command -v conda >/dev/null 2>&1; then
  echo "Error: conda not found. Please install Miniconda/Anaconda first." >&2
  exit 1
fi

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"

if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  echo "Error: conda environment '${ENV_NAME}' does not exist." >&2
  echo "Create it first with: conda env create -f env.yml -n ${ENV_NAME}" >&2
  exit 1
fi

conda activate "${ENV_NAME}"

echo "==> Adjusting smmap (habitat-sim 0.1.7 requires smmap>=3.0.1,<4; env.yml pins 4.0.0)..."
conda install -y -c conda-forge "smmap>=3.0.1,<4"

echo "==> Installing habitat-sim ${HABITAT_SIM_VERSION} (headless) via conda..."
conda install -y -c conda-forge -c aihabitat \
  "habitat-sim=${HABITAT_SIM_VERSION}" headless

echo "==> Installing habitat-lab ${HABITAT_LAB_TAG} from source..."
if [[ ! -d "${INSTALL_DIR}/.git" ]]; then
  mkdir -p "$(dirname "${INSTALL_DIR}")"
  git clone --branch "${HABITAT_LAB_TAG}" --depth 1 \
    https://github.com/facebookresearch/habitat-lab.git "${INSTALL_DIR}"
fi

cd "${INSTALL_DIR}"

# TF 1.13.1 is not published for Python 3.8; env.yml already pins tensorflow 2.x.
RL_REQS="${INSTALL_DIR}/habitat_baselines/rl/requirements.txt"
if [[ -f "${RL_REQS}" ]]; then
  sed -i '/^tensorflow==/d; /^tb-nightly/d' "${RL_REQS}"
fi

if [[ -f requirements.txt ]]; then
  pip install -r requirements.txt
fi
if [[ -f habitat_baselines/rl/requirements.txt ]]; then
  echo "==> Installing habitat_baselines RL deps (tensorflow/tb-nightly removed for Python 3.8)..."
  pip install -r habitat_baselines/rl/requirements.txt
fi

# v0.1.7 uses the root setup.py with --all (habitat-lab + habitat-baselines).
# Dependency resolution may warn on numpy/numba pins from env.yml; imports are the real check.
if ! python setup.py develop --all; then
  echo "Warning: setup.py develop --all reported errors (often numpy/numba version pins)."
  echo "         Continuing to verify imports..."
fi

echo "==> Verifying installation..."
python - <<'PY'
import habitat
import habitat_sim
import habitat_baselines

print("habitat-sim:", habitat_sim.__version__)
print("habitat:", getattr(habitat, "__version__", "OK"))
print("habitat_baselines: OK")
PY

echo
echo "Done. Habitat is installed in conda env '${ENV_NAME}'."
echo "For VLN-CE simulation/evaluation, also follow ETPNav/VLN-CE docs to set up"
echo "habitat_extensions and Matterport3D scene data."
