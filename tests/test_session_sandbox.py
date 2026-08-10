"""Tests for the persistent-session sandbox (rltool.sandbox.session).

Written against the same two principles as tests/test_sandbox_security.py:

  * assert the BOUNDARY, not the behaviour -- these must fail loudly if the
    isolation is ever weakened, not silently pass on an unsandboxed host;
  * prove the sandbox is USEFUL as well as safe (LEARNING L24: 17 security tests
    passed while the sandbox could not run legitimate code).

The session layer adds one failure mode the stateless sandbox did not have: state
now persists, so a bug in the shell protocol corrupts every later turn of an
episode rather than one call. The sentinel/exit-code tests exist for that.

These need podman and a locally-present SWE-smith image; they skip otherwise.

    pytest tests/test_session_sandbox.py -v
"""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rltool.sandbox.session import SessionManager  # noqa: E402


def _an_image() -> str | None:
    if shutil.which("podman") is None:
        return None
    out = subprocess.run(["podman", "images", "--format", "{{.Repository}}"],
                         capture_output=True, text=True).stdout.split()
    imgs = [l for l in out if "swesmith" in l]
    return imgs[0].replace("docker.io/", "") if imgs else None


IMAGE = _an_image()
pytestmark = pytest.mark.skipif(IMAGE is None,
                                reason="podman + a local swesmith image required")


# One loop for the whole module. asyncio.run() per test closes the loop the
# container's subprocess transports are bound to, and every later turn then fails
# with "Event loop is closed" -- the same class of bug as LEARNING L21.
_LOOP = asyncio.new_event_loop()


def run(coro):
    return _LOOP.run_until_complete(coro)


def teardown_module(_mod):
    _LOOP.close()


@pytest.fixture(scope="module")
def session():
    mgr = SessionManager()
    sid = run(mgr.create(IMAGE))
    yield mgr, sid
    run(mgr.close(sid))


# --------------------------------------------------------------- usefulness
def test_shell_executes(session):
    mgr, sid = session
    r = run(mgr.exec(sid, "echo hello"))
    assert r.ok and r.stdout.strip() == "hello"


def test_repo_and_python_env_present(session):
    """The episode must start inside the checkout with the task's env active."""
    mgr, sid = session
    assert run(mgr.exec(sid, "pwd")).stdout.strip() == "/testbed"
    r = run(mgr.exec(sid, "python -c 'import sys; print(sys.version_info[0])'"))
    assert r.ok and r.stdout.strip() == "3"


def test_pytest_runs(session):
    """A repo test suite must actually execute -- this is the reward signal."""
    mgr, sid = session
    r = run(mgr.exec(sid, "python -m pytest --collect-only -q 2>&1 | tail -2", timeout_s=300))
    assert "error" not in r.stdout.lower() or "test" in r.stdout.lower()


# ------------------------------------------------- persistence (the new thing)
def test_filesystem_state_persists_across_turns(session):
    mgr, sid = session
    run(mgr.exec(sid, "echo persisted > /tmp/state_probe"))
    assert run(mgr.exec(sid, "cat /tmp/state_probe")).stdout.strip() == "persisted"


def test_shell_variables_persist_across_turns(session):
    """Proves ONE long-lived shell, not `podman exec` per command."""
    mgr, sid = session
    run(mgr.exec(sid, "export PROBE_VAR=kept"))
    assert run(mgr.exec(sid, "echo $PROBE_VAR")).stdout.strip() == "kept"


def test_cwd_persists_across_turns(session):
    mgr, sid = session
    run(mgr.exec(sid, "cd /tmp"))
    assert run(mgr.exec(sid, "pwd")).stdout.strip() == "/tmp"
    run(mgr.exec(sid, "cd /testbed"))


def test_exit_codes_are_reported(session):
    """The sentinel carries $?; without it the agent cannot tell pass from fail."""
    mgr, sid = session
    assert run(mgr.exec(sid, "true")).exit_code == 0
    assert run(mgr.exec(sid, "false")).exit_code == 1
    # NOT a bare `exit`: that terminates the episode's shell, which is the very
    # thing being tested. Use a subshell to produce an arbitrary status.
    assert run(mgr.exec(sid, "sh -c 'exit 42'")).exit_code == 42


# ------------------------------------------------------------------ isolation
def test_no_network(session):
    mgr, sid = session
    r = run(mgr.exec(sid, "timeout 5 python -c \"import socket;"
                          "socket.create_connection(('1.1.1.1',53),timeout=3)\""))
    assert r.exit_code != 0, "container reached the network"


def test_host_home_not_visible(session):
    """Note: no pipe. `ls ... | tail` returns tail's status and would mask this."""
    mgr, sid = session
    assert run(mgr.exec(sid, "ls /home/jiangyifan")).exit_code != 0


def test_sessions_are_isolated_from_each_other():
    mgr = SessionManager()
    a = run(mgr.create(IMAGE))
    b = run(mgr.create(IMAGE))
    try:
        run(mgr.exec(a, "echo secret > /tmp/only_in_a"))
        assert run(mgr.exec(b, "cat /tmp/only_in_a")).exit_code != 0
    finally:
        run(mgr.close_all())


def test_command_timeout_is_enforced():
    """Runs on its OWN session: a timeout desynchronises the sentinel stream, so
    the manager marks the session dead and every later turn would fail."""
    mgr = SessionManager()
    sid = run(mgr.create(IMAGE))
    try:
        r = run(mgr.exec(sid, "sleep 60", timeout_s=3))
        # bound generously: the cleanup shells into the container to kill strays
        assert r.timed_out and r.duration_s < 45
    finally:
        run(mgr.close(sid))


# -------------------------------------------------------------------- grading
def test_diff_includes_untracked_files():
    """A new file the agent creates MUST reach the graded patch.

    Plain `git diff` lists tracked files only, so without `git add -AN` a new
    module is silently absent from the patch and a correct fix scores 0 with no
    visible cause. Measured before the fix: a 2507-byte diff that omitted the edit.
    """
    mgr = SessionManager()
    sid = run(mgr.create(IMAGE))
    try:
        run(mgr.exec(sid, "printf 'VALUE = 1\\n' > /testbed/agent_new_module.py"))
        assert "agent_new_module.py" in run(mgr.diff(sid))
    finally:
        run(mgr.close(sid))


def test_diff_includes_modifications():
    mgr = SessionManager()
    sid = run(mgr.create(IMAGE))
    try:
        run(mgr.exec(sid, "f=$(git ls-files '*.py' | head -1); echo '# probe' >> $f"))
        assert "# probe" in run(mgr.diff(sid))
    finally:
        run(mgr.close(sid))


# --------------------------------------------------------------------- hygiene
def test_close_removes_the_container():
    mgr = SessionManager()
    sid = run(mgr.create(IMAGE))
    name = mgr._sessions[sid].container
    run(mgr.close(sid))
    out = subprocess.run(["podman", "ps", "--format", "{{.Names}}"],
                         capture_output=True, text=True).stdout
    assert name not in out
    assert mgr.open_sessions == 0
