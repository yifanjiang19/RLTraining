# Pick the GPU with the most free memory; emit "IDX UTIL FREE_MIB".
#
# vLLM's gpu_memory_utilization is the fraction of TOTAL device memory that vLLM
# will claim FOR ITSELF, and it must fit inside what is currently FREE:
#   "Free memory on device cuda:0 (29.73/79.18 GiB) on startup is less than
#    desired GPU memory utilization (0.933, 73.87 GiB)"
# On a GPU shared with another user's job, free memory is a moving target, so
# this recomputes at launch and leaves a headroom margin rather than hardcoding.
pick_gpu() {
  local need_mib=${1:-24000} margin=${2:-3000}
  nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader \
   | awk -F'[, ]+' -v need="$need_mib" -v m="$margin" '
       {free=$4-$2; if (free>best) {best=free; idx=$1; tot=$4}}
       END {
         if (best < need+m) { print "NONE", best; exit 1 }
         printf "%s %.3f %d\n", idx, (best-m)/tot, best
       }'
}
