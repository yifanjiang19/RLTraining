#!/usr/bin/env bash
# Post-training eval. Identical harness and flags to 02_eval_base.sh -- any
# divergence would make the before/after delta meaningless (PLAN.md risk #3).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/env/activate.sh"
source "${ROOT}/scripts/_gpu_guard.sh"; clear_stale_gpu
bash "${ROOT}/scripts/run_sandbox.sh"
python -u -W ignore -m rltool.eval.run_eval \
  --model "${ROOT}/results/grpo" \
  --out "${ROOT}/results/trained.json" \
  --arms both --seed 0 "$@" 2>&1 | tee "${ROOT}/results/logs/eval_trained.log"
