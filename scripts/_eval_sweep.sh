#!/usr/bin/env bash
# Serially eval checkpoints of a run on the 4 benchmarks (tool arm, flags matched
# to the evalplus training config). One GPU -> runs are sequential. Throwaway
# helper, not for committing.
# Usage: CUDA_VISIBLE_DEVICES=N bash _eval_sweep.sh <run-dirname> <step> [step ...]
#   e.g. CUDA_VISIBLE_DEVICES=3 bash _eval_sweep.sh grpo_20260722_010320Z 200 300 400 500
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/env/activate.sh"
RUN="$1"; shift
TAG="${RUN#grpo_}"
GPU="${CUDA_VISIBLE_DEVICES:-3}"

for c in "$@"; do
  echo "===== $(date -u +%H:%M:%SZ) eval ${RUN}/checkpoint-${c} on GPU ${GPU} ====="
  CUDA_VISIBLE_DEVICES="${GPU}" python -m rltool.eval.run_eval \
    --model "${ROOT}/results/${RUN}/checkpoint-${c}" \
    --benchmarks gsm8k,math500,humaneval,mbpp \
    --arms tool \
    --evalplus-prompt --repair-turns 1 --max-tool-calls 3 --max-completion-tokens 1024 \
    --gpu-fraction "${GPU_FRACTION:-0.30}" \
    --out "${ROOT}/results/eval_${TAG}_ckpt${c}.json" \
    || echo "!! FAILED ${RUN} checkpoint-${c}"
done
echo "===== $(date -u +%H:%M:%SZ) SWEEP DONE ====="
