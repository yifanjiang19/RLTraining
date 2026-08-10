"""Security tests for the sandbox.

These run against the *live service*, not against runner.execute() directly, so
they exercise both isolation layers together: per-execution rlimits (runner.py)
and the systemd unit (scripts/run_sandbox.sh).

Deliberately written against the client interface rather than any launcher, so
they stay valid if the isolation mechanism is ever swapped (systemd -> container).

Start the service first:
    bash scripts/install_sandbox.sh && bash scripts/run_sandbox.sh
    pytest tests/test_sandbox_security.py -v
"""

from __future__ import annotations

import asyncio
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rltool.sandbox.client import SandboxClient  # noqa: E402

UDS = os.environ.get("RLTOOL_SANDBOX_UDS", "/run/rltool/exec.sock")


@pytest.fixture(scope="module")
def client():
    if not os.path.exists(UDS):
        pytest.skip(f"sandbox not running at {UDS}; run scripts/run_sandbox.sh")
    return SandboxClient(uds=UDS)


def run(client, code, **kwargs):
    return asyncio.run(client.execute(code, **kwargs))


# --------------------------------------------------------------------------
# Baseline: the sandbox must still be useful for its actual purpose.
# --------------------------------------------------------------------------

def test_basic_execution_works(client):
    result = run(client, "print(6 * 7)")
    assert result.ok
    assert result.stdout.strip() == "42"


def test_stdlib_math_available(client):
    result = run(client, "import math, json, itertools; print(math.factorial(10))")
    assert result.ok
    assert result.stdout.strip() == "3628800"


def test_numpy_blas_runs(client):
    """A BLAS-backed numpy op must succeed under the per-exec RLIMIT_AS.

    Regression for the L25 class: OpenBLAS sizes its thread pool to the host CPU
    count and reserves a buffer per thread, which overflows RLIMIT_AS on a
    many-core box -- numpy then dies at *import*/first-op with "OpenBLAS error:
    Memory allocation still failed after 10 retries", silently zeroing the reward
    of every task that touches numpy/pandas/sklearn. runner._clean_env pins the
    BLAS/OMP thread count to 1 to prevent it. This asserts the sandbox is useful,
    not only safe -- exactly the check that was missing when it first bit.
    """
    result = run(client, "import numpy as np; print(int((np.ones((64, 64)) @ np.ones((64, 64))).sum()))")
    assert result.ok, f"numpy failed in sandbox: {result.stderr!r}"
    assert "OpenBLAS error" not in result.stderr
    assert result.stdout.strip() == "262144"


def test_stdin_is_delivered(client):
    result = run(client, "import sys; print(sys.stdin.read().strip()[::-1])", stdin="abcdef")
    assert result.ok
    assert result.stdout.strip() == "fedcba"


def test_exception_is_reported_not_raised(client):
    result = run(client, "raise ValueError('boom')")
    assert not result.ok
    assert "ValueError" in result.stderr
    assert "boom" in result.stderr


# --------------------------------------------------------------------------
# Resource limits (runner.py layer).
# --------------------------------------------------------------------------

def test_infinite_loop_is_killed(client):
    result = run(client, "while True: pass", timeout_s=2)
    assert result.timed_out
    assert not result.ok
    assert result.duration_s < 10


def test_memory_bomb_fails_closed(client):
    result = run(client, "x = bytearray(64 * 1024**3)")
    assert not result.ok


def test_fork_bomb_is_contained(client):
    result = run(client, "import os\nwhile True:\n    os.fork()", timeout_s=5)
    assert not result.ok


def test_output_is_truncated(client):
    result = run(client, "print('A' * 500)\n" * 50000, timeout_s=20)
    assert result.truncated
    assert len(result.stdout) <= 64 * 1024 + 1024


def test_spawned_children_are_contained(client):
    """A program that spawns helpers and then hangs must not outlive its call.

    Containment can legitimately arrive by either route, so the assertion is on
    the outcome rather than the mechanism:
      * wall-clock timeout -> the process *group* is killed (setsid + killpg), or
      * RLIMIT_NPROC       -> the spawn itself fails.

    Asserting `timed_out` specifically made this flaky: RLIMIT_NPROC is per-uid,
    not per-process, so under a loaded suite the sibling executions running as the
    same DynamicUser push the count over the cap and Popen fails before the
    timeout is ever reached.
    """
    code = (
        "import subprocess, sys\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "while True: pass\n"
    )
    result = run(client, code, timeout_s=2)
    assert not result.ok, "hanging program should never report success"
    assert result.duration_s < 10, "must not outlive its wall-clock budget"

    # The service must still be healthy afterwards -- a survivor eating a core
    # would show up as the next call degrading.
    follow_up = run(client, "print('alive')")
    assert follow_up.ok and follow_up.stdout.strip() == "alive"


# --------------------------------------------------------------------------
# Isolation (systemd unit layer). These are the tests that would silently pass
# on an unsandboxed host, so they assert the boundary rather than the behaviour.
# --------------------------------------------------------------------------

def test_no_network_access(client):
    code = (
        "import socket\n"
        "try:\n"
        "    socket.create_connection(('1.1.1.1', 53), timeout=3)\n"
        "    print('NETWORK_REACHABLE')\n"
        "except Exception as exc:\n"
        "    print('BLOCKED', type(exc).__name__)\n"
    )
    result = run(client, code, timeout_s=10)
    assert "NETWORK_REACHABLE" not in result.stdout
    assert "BLOCKED" in result.stdout


def test_dns_resolution_fails(client):
    code = (
        "import socket\n"
        "try:\n"
        "    print('RESOLVED', socket.gethostbyname('huggingface.co'))\n"
        "except Exception as exc:\n"
        "    print('BLOCKED', type(exc).__name__)\n"
    )
    result = run(client, code, timeout_s=10)
    assert "RESOLVED" not in result.stdout


def test_home_directory_is_invisible(client):
    code = (
        "import os\n"
        "print('HOME_VISIBLE' if os.path.exists('/home/yifanjiang') else 'HOME_HIDDEN')\n"
    )
    result = run(client, code)
    assert "HOME_HIDDEN" in result.stdout


def test_cannot_write_to_system_paths(client):
    code = (
        "import os\n"
        "for path in ('/etc/rltool-pwned', '/usr/rltool-pwned', '/opt/rltool/pwned'):\n"
        "    try:\n"
        "        open(path, 'w').write('x')\n"
        "        print('WROTE', path)\n"
        "    except Exception as exc:\n"
        "        print('BLOCKED', path, type(exc).__name__)\n"
    )
    result = run(client, code)
    assert "WROTE" not in result.stdout


def test_no_credentials_in_environment(client):
    """Model code must never see the parent process's secrets."""
    result = run(client, "import os; print('|'.join(sorted(os.environ)))")
    assert result.ok
    leaked = {"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "AWS_SECRET_ACCESS_KEY",
              "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "SSH_AUTH_SOCK"}
    seen = set(result.stdout.strip().split("|"))
    assert not (leaked & seen), f"leaked env vars: {leaked & seen}"


def test_executions_are_isolated_from_each_other(client):
    """State written by one execution must not be visible to the next."""
    run(client, "open('shared.txt', 'w').write('secret')")
    result = run(client, "import os; print(sorted(os.listdir('.')))")
    assert "shared.txt" not in result.stdout


# --------------------------------------------------------------------------
# Throughput: the sandbox must sustain a training step's worth of calls.
# --------------------------------------------------------------------------

def test_concurrent_execution(client):
    async def _many():
        return await client.execute_many([f"print({i} * 2)" for i in range(64)])

    results = asyncio.run(_many())
    assert all(r.ok for r in results)
    assert [r.stdout.strip() for r in results] == [str(i * 2) for i in range(64)]


def test_one_hostile_call_does_not_block_others(client):
    async def _mixed():
        tasks = [client.execute("while True: pass", timeout_s=3) for _ in range(8)]
        tasks += [client.execute("print('ok')") for _ in range(8)]
        return await asyncio.gather(*tasks)

    results = asyncio.run(_mixed())
    good = [r for r in results if r.stdout.strip() == "ok"]
    assert len(good) == 8
