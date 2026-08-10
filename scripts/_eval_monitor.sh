#!/bin/bash
# Health check for the sharded SWE-bench Pro A/B run.
#
# Reports one line per shard plus the failure modes this run has actually hit:
#   - EngineDeadError / CUDA OOM  (a neighbour's job grew into our GPU)
#   - engine never started        (>12 min with no first result)
#   - stalled                     (no log write in >12 min while alive)
#   - process gone but shard incomplete
#
# PROCESS IDENTIFICATION: shards are matched by their LOG FILE and the recorded
# slice, never by `pkill -f`/`pgrep -f` on the command line -- that pattern also
# matches the shell running the check (repo rule, LEARNING L19/L32).
#
#   bash scripts/_eval_monitor.sh

cd /home/jiangyifan/coding/RLTraining || exit 1
NOW=$(date +%s)
STALL=1800          # seconds with no log write before we call it stalled
BOOT=1800           # seconds allowed for engine startup before we call it hung

problems=0
total_done=0
total_want=0

printf "=== eval health  %s ===\n" "$(date +%H:%M:%S)"
for f in $(ls -1 /tmp/ab_*.log 2>/dev/null | sort); do
  [ -f "$f" ] || continue
  b=$(basename "$f" .log)
  want=$(grep -oE 'slice \[[0-9]+:[0-9]+\] -> [0-9]+' "$f" 2>/dev/null | grep -oE '[0-9]+$' | head -1)
  [ -z "$want" ] && want=50
  n=$(grep -cE '^\s+\[[0-9]+/' "$f" 2>/dev/null)
  el=$(grep -oE '\([0-9]+s\)$' "$f" 2>/dev/null | tail -1 | tr -dc '0-9')
  mtime=$(stat -c %Y "$f" 2>/dev/null || echo "$NOW")
  age=$(( NOW - mtime ))
  # is a process still writing this log? match on the --out path, which is unique
  out="results/eval/${b#ab_}"
  alive=$(ps -eo args | grep -c "[e]val_agentic.py .*ab_${b#ab_}")
  # 'engine core exited unexpectedly' is the SILENT death: no traceback, no
  # EngineDeadError, and the parent then blocks forever in get_output so a
  # plain is-the-process-alive check reports healthy. Measured on 4 shards.
  oom=$(grep -cE 'EngineDeadError|CUDA out of memory|Engine core initialization failed|engine core exited unexpectedly' "$f" 2>/dev/null)
  finished=$(grep -cE '^== swebp RESULT' "$f" 2>/dev/null)

  total_done=$(( total_done + n )); total_want=$(( total_want + want ))
  state="ok"
  if [ "$finished" -gt 0 ]; then state="DONE"
  elif [ "$oom" -gt 0 ]; then state="ENGINE-DEAD"; problems=$((problems+1))
  elif [ "$alive" -eq 0 ]; then state="PROC-GONE"; problems=$((problems+1))
  elif [ "$n" -eq 0 ] && [ "$age" -gt "$BOOT" ]; then state="BOOT-HUNG"; problems=$((problems+1))
  elif [ "$age" -gt "$STALL" ]; then state="STALLED?"; problems=$((problems+1))
  elif [ "$age" -gt 600 ]; then state="slow"
  fi

  if [ -n "$el" ] && [ "$n" -gt 0 ]; then
    eta=$(awk -v n="$n" -v t="$want" -v e="$el" 'BEGIN{printf "%.0f",(t-n)*(e/n)/60}')
    rate=$(awk -v n="$n" -v e="$el" 'BEGIN{printf "%.0f",e/n}')
  else eta="-"; rate="-"; fi
  printf "  %-20s %3s/%-3s  rate=%4ss  eta=%4s min  last=%3ss  %s\n" \
         "$b" "$n" "$want" "$rate" "$eta" "$age" "$state"
done

echo "  ----"
printf "  TOTAL %s/%s   load=%s   containers=%s\n" \
  "$total_done" "$total_want" "$(cut -d' ' -f1 /proc/loadavg)" \
  "$(timeout 25 podman ps --filter name=rltool- -q 2>/dev/null | wc -l)"

# GPUs: flag any of ours that is idle, and show headroom for the neighbours
echo "  gpu util/free:"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader \
 | awk -F'[, ]+' '{printf "    gpu%s %3s%%  free=%5dMiB\n",$1,$2,$6-$4}'

# our orphaned vLLM engine children (parent reparented to systemd) hold whole GPUs
orph=0
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d ' '); do
  [ -d /proc/$p ] || continue
  [ "$(stat -c %U /proc/$p 2>/dev/null)" = "$(id -un)" ] || continue
  pp=$(awk '{print $4}' /proc/$p/stat 2>/dev/null)
  [ "$(ps -o comm= -p "$pp" 2>/dev/null)" = "systemd" ] && { echo "    ORPHAN engine pid=$p holding GPU"; orph=$((orph+1)); }
done

if [ "$problems" -eq 0 ] && [ "$orph" -eq 0 ]; then
  echo "  STATUS: healthy"
else
  echo "  STATUS: $problems shard problem(s), $orph orphan engine(s) -- needs attention"
fi
