#!/usr/bin/env bash
# THE MAIN RUN. Seeded; see configs/grpo_1.5b.yaml for every hyperparameter.
#
# Logs go to results/logs/train_<UTC timestamp>.log, never a fixed name, and
# results/logs/train_latest.log is repointed at the newest run. Two reasons:
#   * a fixed name means each run truncates the previous one, so a monitor still
#     tailing it replays stale content as if it were new (LEARNING.md L17)
#   * failed runs stay on disk for comparison instead of needing hand-renaming
# Downstream tooling reads the symlink, so a stable path still exists.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/env/activate.sh"
source "${ROOT}/scripts/_gpu_guard.sh"; clear_stale_gpu
bash "${ROOT}/scripts/run_sandbox.sh"

# Run 20260719_031952Z OOM'd at step 64/150 with 16.11 GiB "reserved but
# unallocated" -- 12% of the GPU lost to allocator fragmentation, more than the
# 15.35 GiB allocation that actually failed. Expandable segments let the caching
# allocator grow a segment instead of stranding it at its original size, which is
# what fragments under the varying sequence lengths a tool-use rollout produces.
# The CUDA OOM message itself recommends this.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

RUN_ID="$(date -u +%Y%m%d_%H%M%SZ)"
mkdir -p "${ROOT}/results/logs"
LOG="${ROOT}/results/logs/train_${RUN_ID}.log"
ln -sfn "${LOG}" "${ROOT}/results/logs/train_latest.log"

echo "==> run id ${RUN_ID}"
echo "==> log    ${LOG}"

python -u -W ignore -m rltool.train.grpo \
  --config "${ROOT}/configs/grpo_1.5b.yaml" \
  --run-id "${RUN_ID}" "$@" 2>&1 | tee "${LOG}" &
TRAIN_PID=$!

# Record the PID rather than re-deriving it later by matching command lines: a
# pattern that appears in the checker matches the checker (LEARNING.md L19, L32).
echo "${TRAIN_PID}" > "${ROOT}/results/logs/train_${RUN_ID}.pid"
ln -sfn "${ROOT}/results/logs/train_${RUN_ID}.pid" "${ROOT}/results/logs/train_latest.pid"

wait "${TRAIN_PID}"
echo "==> finished. log: ${LOG}"
