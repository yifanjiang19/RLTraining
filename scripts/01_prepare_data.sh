#!/usr/bin/env bash
# Build train/eval parquet: load -> metadata prefilter -> decontaminate.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/env/activate.sh"
python -u -W ignore -m rltool.data.prepare --out "${ROOT}/data" --seed 0 "$@"
