#!/usr/bin/env bash
# Baseline eval, before any training. Also the hour-6 gate: if tool-augmented
# accuracy here is ~0, the tool loop is broken and RL cannot rescue it.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/env/activate.sh"
source "${ROOT}/scripts/_gpu_guard.sh"; clear_stale_gpu
bash "${ROOT}/scripts/run_sandbox.sh"
python -u -W ignore -m rltool.eval.run_eval \
  --model "${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}" \
  --out "${ROOT}/results/base.json" \
  --arms both --seed 0 "$@" 2>&1 | tee "${ROOT}/results/logs/eval_base.log"
