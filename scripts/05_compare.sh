#!/usr/bin/env bash
# Paired before/after comparison with significance tests.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/env/activate.sh"
python -u -W ignore -m rltool.eval.compare \
  --base "${ROOT}/results/base.json" \
  --treated "${ROOT}/results/trained.json" \
  --out "${ROOT}/results/tables/comparison.json" \
  | tee "${ROOT}/results/tables/comparison.txt"
