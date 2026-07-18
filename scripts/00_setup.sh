#!/usr/bin/env bash
# One-time setup: conda envs, sandbox install, model + dataset download.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA="${RLTOOL_CONDA:-$HOME/miniforge3}"

if [[ ! -x "${CONDA}/bin/conda" ]]; then
  echo "==> installing miniforge to ${CONDA}"
  curl -fsSL -o /tmp/miniforge.sh \
    "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"
  bash /tmp/miniforge.sh -b -p "${CONDA}"
fi

echo "==> creating conda env 'rltool'"
"${CONDA}/bin/conda" create -y -q -n rltool python=3.12
PIP="${CONDA}/envs/rltool/bin/pip"
# vllm first: it pins torch. Never pip-install flash-attn -- it builds from
# source and can take hours. vLLM bundles its own attention kernels.
$PIP install vllm
$PIP install trl transformers datasets accelerate math-verify httpx pytest pyyaml pandas

echo "==> installing sandbox service to /opt/rltool"
bash "${ROOT}/scripts/install_sandbox.sh"

echo "==> downloading model + datasets"
source "${ROOT}/env/activate.sh"
hf download Qwen/Qwen2.5-1.5B-Instruct

echo "==> freezing versions"
$PIP freeze > "${ROOT}/env/requirements.lock.txt"
echo "==> setup complete. Next: bash scripts/01_prepare_data.sh"
