#!/usr/bin/env bash
# Post-training: re-baseline, evaluate the checkpoint, compare, plot.
#
# The base model is re-evaluated here rather than reusing earlier numbers. Those
# were measured against a sandbox that lacked sympy and numpy while the system
# prompt advertised them, so every compliant rollout died with
# ModuleNotFoundError. Comparing a checkpoint evaluated on the fixed sandbox
# against baselines from the broken one would credit the sandbox fix to RL.
# Both arms must see identical tooling -- the same parity rule as PLAN.md risk #3,
# applied to the environment rather than the prompt.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/env/activate.sh"
source "${ROOT}/scripts/_gpu_guard.sh"

CKPT="${CKPT:-${ROOT}/results/grpo_latest}"
LIMIT_ARG="${LIMIT:+--limit ${LIMIT}}"

bash "${ROOT}/scripts/run_sandbox.sh"

echo "############ 1/4  base model, FIXED sandbox ############"
clear_stale_gpu
python -u -W ignore -m rltool.eval.run_eval \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --out "${ROOT}/results/base.json" \
  --arms both --seed 0 ${LIMIT_ARG} 2>&1 \
  | tee "${ROOT}/results/logs/eval_base.log" | grep -E "^    |^==>"

echo "############ 2/4  trained checkpoint ############"
clear_stale_gpu
python -u -W ignore -m rltool.eval.run_eval \
  --model "${CKPT}" \
  --out "${ROOT}/results/trained.json" \
  --arms both --seed 0 ${LIMIT_ARG} 2>&1 \
  | tee "${ROOT}/results/logs/eval_trained.log" | grep -E "^    |^==>"

echo "############ 3/4  paired comparison ############"
python -u -W ignore -m rltool.eval.compare \
  --base "${ROOT}/results/base.json" \
  --treated "${ROOT}/results/trained.json" \
  --out "${ROOT}/results/tables/comparison.json" \
  | tee "${ROOT}/results/tables/comparison.txt"

echo "############ 4/4  training curves ############"
python -u -W ignore -m rltool.eval.plot_curves \
  --log "${ROOT}/results/logs/train_latest.log" \
  --out "${ROOT}/results/curves/training.png"

echo "done. results/tables/comparison.txt and results/curves/training.png"
