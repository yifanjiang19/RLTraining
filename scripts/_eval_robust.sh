#!/usr/bin/env bash
# Robust checkpoint eval for a VOLATILE shared host: for each checkpoint, pick the
# GPU with the most free memory right now and retry on transient contention
# failures (vLLM aborts at init if free mem < gpu_memory_utilization*total).
# run_eval writes its JSON only on full success, so [ -f out ] is a clean success
# test and already-done checkpoints are skipped. Throwaway helper, not committed.
# Usage: bash _eval_robust.sh <run-dirname> <step> [step ...]
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/env/activate.sh"
RUN="$1"; shift
TAG="${RUN#grpo_}"
FRACTION="${GPU_FRACTION:-0.22}"     # 0.22*81.5 ~= 18 GiB: enough KV, small enough to fit under contention
NEED_MIB="${NEED_MIB:-20000}"        # only attempt on a GPU with >= this much free (2 GiB margin)
MAX_TRIES="${MAX_TRIES:-10}"
SAMPLES="${SAMPLES:-1}"             # pass@k: >1 draws SAMPLES/problem at temperature TEMP
TEMP="${TEMP:-0.8}"
if [ "$SAMPLES" -gt 1 ]; then EXTRA="--samples ${SAMPLES} --temperature ${TEMP}"; SUFFIX="_passk${SAMPLES}"; else EXTRA=""; SUFFIX=""; fi

pick_gpu() {  # index of the GPU with the most free MiB, if >= NEED_MIB
  nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
    | sort -t',' -k2 -n -r | head -1 \
    | awk -F',' -v need="$NEED_MIB" '{gsub(/ /,"")} $2+0>=need{print $1}'
}

for c in "$@"; do
  out="${ROOT}/results/eval_${TAG}_ckpt${c}${SUFFIX}.json"
  if [ -f "$out" ]; then echo "== ckpt-${c} already done; skip"; continue; fi
  ok=0
  for try in $(seq 1 "$MAX_TRIES"); do
    gpu=$(pick_gpu)
    if [ -z "$gpu" ]; then echo "== $(date -u +%H:%M:%SZ) ckpt-${c} try ${try}: no GPU >= ${NEED_MIB}MiB free; wait 30s"; sleep 30; continue; fi
    echo "===== $(date -u +%H:%M:%SZ) ckpt-${c} try ${try} on GPU ${gpu} (frac ${FRACTION}) ====="
    CUDA_VISIBLE_DEVICES="${gpu}" python -m rltool.eval.run_eval \
      --model "${ROOT}/results/${RUN}/checkpoint-${c}" \
      --benchmarks gsm8k,math500,humaneval,mbpp --arms tool \
      --evalplus-prompt --repair-turns 1 --max-tool-calls 3 --max-completion-tokens 1024 \
      ${EXTRA} \
      --gpu-fraction "${FRACTION}" --out "${out}" || true
    if [ -f "$out" ]; then echo "== ckpt-${c} OK on GPU ${gpu}"; ok=1; break; fi
    echo "== ckpt-${c} try ${try} failed (contention?); wait 20s"; sleep 20
  done
  [ "$ok" = 1 ] || echo "!! ckpt-${c} GAVE UP after ${MAX_TRIES} tries"
done
echo "===== $(date -u +%H:%M:%SZ) ALL DONE ====="
