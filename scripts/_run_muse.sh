#!/bin/bash
# Resilient Muse-Glimmer run.
#
# The 30B HF-backend run is killed by the HOST, not by our code: no traceback, no
# OOM message, GPUs released. The box has ~45 GB free of 2014 GB with ~700 GB of
# swap in use across tenants. A minimal generate() with the same model and memory
# cap survives; adding podman containers is what tips it over.
#
# So rather than fight for RAM, checkpoint progress: --out is rewritten after
# every episode, so a restart with --offset resumes from what already landed.
set -u
cd /home/jiangyifan/coding/RLTraining
source env/activate.sh
export http_proxy=http://fwdproxy:8080 https_proxy=http://fwdproxy:8080 no_proxy=".facebook.com,.fb.com"
export HF_HOME=$PWD/.hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TOTAL=${1:-20}
OUT=results/eval/muse_run.json
for attempt in $(seq 1 12); do
  DONE=$(python - <<PY
import json,os
try: print(len(json.load(open("$OUT"))))
except Exception: print(0)
PY
)
  [ "$DONE" -ge "$TOTAL" ] && { echo "ALL_DONE $DONE/$TOTAL"; break; }
  GPUS=$(nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader \
        | awk -F'[, ]+' '{if($4-$2>24000) printf "%s,",$1}' | sed 's/,$//')
  NG=$(echo "$GPUS" | tr ',' '\n' | grep -c .)
  if [ "$NG" -lt 3 ]; then echo "attempt $attempt: only $NG usable GPUs, waiting"; sleep 120; continue; fi
  echo "attempt $attempt: resuming at offset $DONE on gpu[$GPUS]"
  CUDA_VISIBLE_DEVICES=$GPUS python scripts/eval_agentic.py \
    --bench swebp --backend hf --protocol atem --model meta-models/Muse-Glimmer-30B \
    --device-map auto --gpu-mem-gib 18 --offset "$DONE" --tasks $((TOTAL-DONE)) \
    --max-turns 20 --concurrency 1 --max-ctx 16384 --max-tokens 1024 \
    --save-dir results/eval/muse_run --out "$OUT.part$attempt" \
    >> /tmp/muse_run.log 2>&1
  # merge this attempt's slice into the cumulative file
  python - <<PY
import json,glob,os
rows={}
for f in ["$OUT"]+sorted(glob.glob("$OUT.part*")):
    if os.path.exists(f):
        try:
            for r in json.load(open(f)):
                if r.get("instance_id"): rows[r["instance_id"]]=r
        except Exception: pass
json.dump(list(rows.values()), open("$OUT","w"), indent=1)
print("merged ->", len(rows))
PY
done
