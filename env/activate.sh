# Source this before running anything: `source env/activate.sh`
#
# PATH must include the conda env's bin, not just its python. vLLM's flashinfer
# backend JIT-compiles a sampling kernel at startup and shells out to `ninja`;
# invoking .../envs/rltool/bin/python by absolute path leaves ninja off PATH and
# engine init dies with a bare "Engine core initialization failed", whose real
# cause is only visible in the child process's log.

RLTOOL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RLTOOL_CONDA="${RLTOOL_CONDA:-$HOME/miniforge3}"

export PATH="${RLTOOL_CONDA}/envs/rltool/bin:${PATH}"
export PYTHONPATH="${RLTOOL_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HOME="${HF_HOME:-${RLTOOL_ROOT}/.hf}"
export RLTOOL_SANDBOX_UDS="${RLTOOL_SANDBOX_UDS:-/run/rltool/exec.sock}"
export TOKENIZERS_PARALLELISM=false
export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-WARNING}"
