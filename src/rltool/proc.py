"""Process teardown for scripts that start vLLM.

vLLM runs its engine in a child process, and two failure modes follow from that:

  * A clean exit can hang forever in multiprocessing's atexit handler joining
    that child -- after all work is done, which also strands buffered stdout.
  * `os._exit()` avoids the hang but *orphans* the child, which keeps holding the
    entire GPU. The next run then dies at startup with "Free memory on device
    cuda:0 ... less than desired GPU memory utilization", pointing at the config
    rather than at the real cause.

Doing only one of the two is worse than doing neither, because the failure moves
to a later run. `hard_exit` reaps first, then exits.
"""

from __future__ import annotations

import os
import signal
import sys


def child_pids(pid: int | None = None) -> list[int]:
    """Direct children of `pid`, via /proc with a scan fallback."""
    pid = pid or os.getpid()
    try:
        with open(f"/proc/{pid}/task/{pid}/children") as handle:
            return [int(p) for p in handle.read().split()]
    except OSError:
        pass

    # CONFIG_PROC_CHILDREN not available: scan /proc for matching PPid.
    found = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/status") as handle:
                for line in handle:
                    if line.startswith("PPid:"):
                        if int(line.split()[1]) == pid:
                            found.append(int(entry))
                        break
        except OSError:
            continue
    return found


def reap_children(sig: int = signal.SIGKILL) -> list[int]:
    killed = []
    for pid in child_pids():
        try:
            os.kill(pid, sig)
            killed.append(pid)
        except (ProcessLookupError, PermissionError):
            continue
    return killed


def hard_exit(code: int = 0) -> None:
    """Flush, reap children, exit immediately without atexit handlers."""
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass
    reap_children()
    os._exit(code)
