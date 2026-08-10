#!/bin/bash
# Serial re-pull of the SWE-bench Pro subset images.
# Lives in scripts/ (not /tmp) because /tmp is subject to system cleanup: a
# cleanup removed both this script and ~130 pulled images mid-session, which
# silently shrank an eval from 125 usable instances to 11.
export http_proxy=http://fwdproxy:8080 https_proxy=http://fwdproxy:8080 no_proxy=".facebook.com,.fb.com"
cd /home/jiangyifan/coding/RLTraining
LIST=${1:-data/bench/swebp_todo.txt}
while read -r img; do
  [ -z "$img" ] && continue
  podman image exists "$img" 2>/dev/null && continue
  if timeout 1500 podman pull -q "$img" >/dev/null 2>&1; then echo "ok $img"; else echo "FAIL $img"; fi
done < "$LIST"
echo ALLDONE
