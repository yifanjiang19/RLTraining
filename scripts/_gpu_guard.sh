# Sourced by scripts that start vLLM.
#
# vLLM runs its engine in a child process that can outlive a crashing parent
# while still holding the entire GPU. The next run then fails at startup with
#   "Free memory on device cuda:0 ... less than desired GPU memory utilization"
# which points at the config rather than at the real cause.
#
# PIDs come from nvidia-smi, not from `pkill -f VLLM::EngineCore`: matching on the
# full command line also matches the shell that is running the pkill, so that
# version of this guard killed its own job.
clear_stale_gpu() {
  local pids pid
  pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null || true)
  if [[ -n "${pids}" ]]; then
    echo "==> reaping processes holding the GPU: ${pids//$'\n'/ }"
    for pid in ${pids}; do kill -9 "${pid}" 2>/dev/null || true; done
    sleep 3
  fi
  echo "==> GPU in use before start: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
}
