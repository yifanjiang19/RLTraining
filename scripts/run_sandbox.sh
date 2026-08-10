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
# Usage: bash scripts/run_sandbox.sh [--force]   (concurrency via MAX_CONCURRENCY env)
# Reuses an already-healthy sandbox unless --force is given.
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

# Cold start under the systemd sandbox (DynamicUser + PrivateNetwork + read-only
# FS) takes ~30s to bind the socket -- far slower than a plain import, because the
# fastapi/uvicorn/pydantic tree loads cold in a locked-down namespace. Restarting
# a healthy service on every train/eval launch is pure latency, so reuse one that
# already answers /health. Pass --force to always restart (e.g. after changing
# staged sandbox code with install_sandbox.sh).
if [[ "${1:-}" != "--force" ]] && [[ -S "${SOCKET}" ]] \
   && curl -fsS --max-time 5 --unix-socket "${SOCKET}" http://localhost/health >/dev/null 2>&1; then
  echo "==> sandbox already healthy at ${SOCKET} (pass --force to restart)"
  exit 0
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
  --property="Environment=PYTHONPATH=${PREFIX} PYTHONUNBUFFERED=1" \
  "${PREFIX}/venv/bin/python" -m rltool.sandbox.service \
    --uds "${SOCKET}" --max-concurrency "${MAX_CONCURRENCY}"

# Cold start binds the socket in ~30s under this sandbox, so wait generously. The
# generous ceiling is free because we fail fast the moment the unit dies: a real
# crash returns immediately with logs instead of after the full timeout.
echo -n "==> waiting for socket"
deadline=$((SECONDS + 180))
while (( SECONDS < deadline )); do
  [[ -S "${SOCKET}" ]] && break
  if ! sudo systemctl is-active --quiet "${UNIT}"; then
    echo
    echo "ERROR: ${UNIT} exited before binding the socket. Logs:" >&2
    sudo journalctl -u "${UNIT}" --no-pager -n 40 >&2
    exit 1
  fi
  echo -n "."
  sleep 0.5
done
echo

if [[ ! -S "${SOCKET}" ]]; then
  echo "ERROR: socket never appeared within 180s. Logs:" >&2
  sudo journalctl -u "${UNIT}" --no-pager -n 40 >&2
  exit 1
fi

# The socket file can appear a beat before uvicorn is ready to serve; confirm it
# actually answers rather than handing the trainer a socket that 500s on call 1.
if ! curl -fsS --max-time 5 --unix-socket "${SOCKET}" http://localhost/health >/dev/null; then
  echo "ERROR: socket present but /health did not respond. Logs:" >&2
  sudo journalctl -u "${UNIT}" --no-pager -n 40 >&2
  exit 1
fi

echo "==> sandbox up at ${SOCKET}"
