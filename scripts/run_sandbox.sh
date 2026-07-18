#!/usr/bin/env bash
# Launch the sandbox service inside a systemd transient unit.
#
# The unit is the security boundary. Each property below was verified to actually
# enforce on the target host (see PLAN.md section 4), rather than assumed:
#
#   PrivateNetwork=yes    no network interfaces at all -> model code cannot dial out
#   ProtectHome=yes       /home invisible -> credentials, SSH keys and the repo hidden
#   ProtectSystem=strict  entire filesystem read-only except RuntimeDirectory
#   DynamicUser=yes       transient uid; also implies PrivateTmp and RemoveIPC
#
# The trainer reaches the service over a filesystem UNIX socket, which crosses the
# PrivateNetwork boundary (abstract sockets would not).
#
# Usage: bash scripts/run_sandbox.sh [--max-concurrency N]
set -euo pipefail

PREFIX=/opt/rltool
UNIT=rltool-sandbox
SOCKET=/run/rltool/exec.sock
MAX_CONCURRENCY="${MAX_CONCURRENCY:-32}"

if ! sudo -n true 2>/dev/null; then
  echo "ERROR: passwordless sudo is required (systemd transient unit)." >&2
  exit 1
fi

if [[ ! -x "${PREFIX}/venv/bin/python" ]]; then
  echo "ERROR: ${PREFIX} not installed. Run: bash scripts/install_sandbox.sh" >&2
  exit 1
fi

echo "==> stopping any previous unit"
sudo systemctl stop "${UNIT}" 2>/dev/null || true
sudo systemctl reset-failed "${UNIT}" 2>/dev/null || true

echo "==> starting ${UNIT}"
sudo systemd-run --unit="${UNIT}" --collect \
  --property=DynamicUser=yes \
  --property=RuntimeDirectory=rltool \
  --property=RuntimeDirectoryMode=0777 \
  --property=PrivateNetwork=yes \
  --property=ProtectHome=yes \
  --property=ProtectSystem=strict \
  --property=PrivateTmp=yes \
  --property=NoNewPrivileges=yes \
  --property=RestrictSUIDSGID=yes \
  --property=RestrictRealtime=yes \
  --property=LockPersonality=yes \
  --property=MemoryMax=16G \
  --property=TasksMax=512 \
  --property=CPUQuota=800% \
  --property=Environment=PYTHONPATH=${PREFIX} \
  "${PREFIX}/venv/bin/python" -m rltool.sandbox.service \
    --uds "${SOCKET}" --max-concurrency "${MAX_CONCURRENCY}"

echo -n "==> waiting for socket"
for _ in $(seq 1 100); do
  [[ -S "${SOCKET}" ]] && break
  echo -n "."
  sleep 0.2
done
echo

if [[ ! -S "${SOCKET}" ]]; then
  echo "ERROR: socket never appeared. Logs:" >&2
  sudo journalctl -u "${UNIT}" --no-pager -n 40 >&2
  exit 1
fi

echo "==> sandbox up at ${SOCKET}"
