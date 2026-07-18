#!/usr/bin/env bash
# THE MAIN RUN. Seeded; see configs/grpo_1.5b.yaml for every hyperparameter.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/env/activate.sh"
source "${ROOT}/scripts/_gpu_guard.sh"; clear_stale_gpu
bash "${ROOT}/scripts/run_sandbox.sh"
mkdir -p "${ROOT}/results/logs"
python -u -W ignore -m rltool.train.grpo \
  --config "${ROOT}/configs/grpo_1.5b.yaml" "$@" 2>&1 \
  | tee "${ROOT}/results/logs/train.log"
