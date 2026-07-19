#!/usr/bin/env bash
# Stage the sandbox service outside /home.
#
# This is not optional tidiness. The service runs under systemd with
# ProtectHome=yes, which makes /home invisible to it -- including the repo and
# any conda env living there. If the service code or its interpreter sits under
# /home, the unit fails to start with a bare "No such file or directory".
#
# Usage: bash scripts/install_sandbox.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PREFIX=/opt/rltool

if ! sudo -n true 2>/dev/null; then
  echo "ERROR: passwordless sudo is required to install and run the sandbox." >&2
  echo "       The sandbox relies on systemd transient units for isolation." >&2
  exit 1
fi

echo "==> creating ${PREFIX}"
sudo mkdir -p "${PREFIX}"

echo "==> creating venv (system python, outside /home)"
if [[ ! -x "${PREFIX}/venv/bin/python" ]]; then
  sudo python3 -m venv "${PREFIX}/venv"
fi
sudo "${PREFIX}/venv/bin/pip" -q install --upgrade pip
sudo "${PREFIX}/venv/bin/pip" -q install fastapi "uvicorn[standard]" pydantic
# sympy and numpy are part of the tool contract, not extras: the math system
# prompt tells the model they are available and the worked example imports sympy.
# Without them every rollout that follows the prompt's own instructions dies with
# ModuleNotFoundError and is scored as a failure.
sudo "${PREFIX}/venv/bin/pip" -q install sympy numpy

# Packages the TRAINING TASKS' OWN TESTS import. Same class of bug as sympy/numpy
# above (LEARNING.md L25) but from the data side rather than the prompt side: if a
# task's tests `import pandas` and the sandbox lacks it, every rollout on that task
# dies with ModuleNotFoundError before a single assertion runs. All G rollouts
# score 0, the group has no reward spread, and GRPO gets nothing -- a guaranteed
# dead group, invisible in the metrics.
#
# Measured over data/train.parquet: 392 of 5998 code tasks (6.5%) import a module
# this venv did not have.
#
#   pytest      321 tasks   KodCode tests use pytest.raises(...) for error cases.
#                           The harness still execs tests directly rather than
#                           running pytest -- this only makes the IMPORT resolve.
#   pandas       53
#   matplotlib   19         Agg backend forced below; there is no display, and
#                           ProtectSystem=strict blocks writes anyway.
#   sklearn      12
#   seaborn      10
#   PIL           5
#
# torch (22 tasks) is deliberately NOT installed: ~2.5GB for 0.4% of tasks, and
# the trainer-side deps are kept out of this venv on purpose (see the staging
# comment below).
sudo "${PREFIX}/venv/bin/pip" -q install pytest pandas matplotlib scikit-learn seaborn pillow
sudo "${PREFIX}/venv/bin/python" -c "import matplotlib; matplotlib.use('Agg')"

echo "==> staging sandbox package (sandbox subpackage only)"
sudo rm -rf "${PREFIX}/rltool"
sudo mkdir -p "${PREFIX}/rltool/sandbox"
sudo cp "${REPO_ROOT}/src/rltool/__init__.py"          "${PREFIX}/rltool/__init__.py"
sudo cp "${REPO_ROOT}/src/rltool/sandbox/__init__.py"  "${PREFIX}/rltool/sandbox/__init__.py"
sudo cp "${REPO_ROOT}/src/rltool/sandbox/runner.py"    "${PREFIX}/rltool/sandbox/runner.py"
sudo cp "${REPO_ROOT}/src/rltool/sandbox/service.py"   "${PREFIX}/rltool/sandbox/service.py"

# Only the sandbox subpackage is staged: the trainer-side modules import torch and
# trl, which are deliberately absent from this venv. Smaller surface, and an
# accidental import fails loudly instead of silently widening what model code can reach.

sudo chmod -R a+rX "${PREFIX}"
echo "==> installed to ${PREFIX}"
"${PREFIX}/venv/bin/python" -c "import sys; sys.path.insert(0,'${PREFIX}'); import rltool.sandbox.service; print('import check OK')"
