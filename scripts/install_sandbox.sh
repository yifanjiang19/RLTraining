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
