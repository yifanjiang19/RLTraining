"""Persistent per-episode containers with a live shell.

The existing sandbox (`sandbox/runner.py`) creates a tempdir, runs one program,
and `rmtree`s it in a `finally` (:117-121, :178). That is exactly right for a
stateless `<python>` tool and structurally impossible for an agent: turn N+1
cannot see the file turn N edited, so the model can never explore a repo, run its
tests, read the failure, and try again. P1 measured what that costs -- single-turn
exact-diff generation left `frac_reward_zero_std` at 1.0 on most steps, i.e. no
gradient at all.

This module adds the missing shape:

    sid  = await mgr.create(image, setup_patch=bug)   # container, bug injected
    out  = await mgr.exec(sid, "grep -rn foo src/")   # many turns, state persists
    out  = await mgr.exec(sid, "python -m pytest ...")
    await mgr.close(sid)

STATE PERSISTS because one bash process lives for the whole episode. Commands are
written to its stdin and delimited by a random sentinel carrying the exit status,
so `cd`, exported vars, and background processes survive between turns -- which
`podman exec` per command would not give us.

The sentinel is randomised per session: a fixed marker could be printed by the
model's own code (or by a test's output) and would let a rollout forge the end of
a command and its exit status. Same threat model as the reward-forging tests in
tests/test_rewards.py.

Isolation per session: rootless podman, `--network=none` by default, cpu/memory
caps, pids-limit, and a hard timeout on every command. A reaper removes containers
whose session was never closed (a crashed trainer must not leak containers holding
disk and memory).
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import os
import secrets
import shlex
import time

REGISTRY = "docker.io"
DEFAULT_CPUS = "2"
DEFAULT_MEMORY = "4g"
DEFAULT_PIDS = "512"
DEFAULT_CMD_TIMEOUT_S = 120.0
DEFAULT_WORKDIR = "/testbed"
CONDA_ACTIVATE = "source /opt/miniconda3/etc/profile.d/conda.sh && conda activate testbed"
MAX_OUTPUT_CHARS = 16_000


@dataclasses.dataclass
class ExecOut:
    stdout: str
    exit_code: int | None      # None = timeout or dead shell
    timed_out: bool
    truncated: bool
    duration_s: float

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out


@dataclasses.dataclass
class _Session:
    sid: str
    container: str
    proc: asyncio.subprocess.Process
    sentinel: str
    lock: asyncio.Lock
    created: float
    dead: bool = False


class SessionManager:
    """Owns the lifetime of every episode container.

    ONE EVENT LOOP. Every session holds an asyncio subprocess transport bound to
    the loop that created it, so a manager may only be driven from that loop.
    Calling into it from a second `asyncio.run(...)` raises "Event loop is closed"
    / "attached to a different loop" on the NEXT turn, i.e. mid-episode. This is
    LEARNING L21 in a new place (SandboxClient hit it with a Semaphore built in
    __init__). In training, drive it from the persistent loop that train/grpo.py
    already keeps for exactly this reason (`_AsyncRunner`), never from a fresh
    asyncio.run per reward call.
    """

    def __init__(self, cpus: str = DEFAULT_CPUS, memory: str = DEFAULT_MEMORY,
                 pids: str = DEFAULT_PIDS, network: bool = False,
                 workdir: str = DEFAULT_WORKDIR,
                 preamble: str = CONDA_ACTIVATE,
                 clear_entrypoint: bool = False) -> None:
        # `preamble` and `clear_entrypoint` exist for the benchmark harnesses.
        # SWE-smith images are conda-based with the checkout at /testbed and no
        # ENTRYPOINT; SWE-bench Pro images (jefzda/sweap-images) put the repo at
        # /app, have no conda env, and set ENTRYPOINT=/bin/bash -- which turns
        # our `sleep infinity` argv into `bash sleep infinity` and exits at once.
        # Defaults reproduce the training behaviour exactly.
        self.cpus, self.memory, self.pids = cpus, memory, pids
        self.network, self.workdir = network, workdir
        self.preamble = preamble
        self.clear_entrypoint = clear_entrypoint
        self._sessions: dict[str, _Session] = {}

    # ---------------------------------------------------------------- lifetime
    async def create(self, image: str, setup_patch: str | None = None,
                     start_timeout_s: float = 180.0) -> str:
        sid = secrets.token_hex(8)
        name = f"rltool-{sid}"
        run = [
            "podman", "run", "-d", "--rm", "--name", name,
            f"--cpus={self.cpus}", f"--memory={self.memory}", f"--pids-limit={self.pids}",
            "--workdir", self.workdir,
        ]
        if not self.network:
            run.append("--network=none")
        if self.clear_entrypoint:
            run.append("--entrypoint=")
        # `sleep infinity` keeps the container alive; the agent's shell is attached
        # separately so a crashed shell does not destroy the episode's filesystem.
        run += [f"{REGISTRY}/{image}", "sleep", "infinity"]

        p = await asyncio.create_subprocess_exec(
            *run, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        out, _ = await asyncio.wait_for(p.communicate(), timeout=start_timeout_s)
        if p.returncode != 0:
            raise RuntimeError(f"container start failed: {out.decode()[:300]}")

        sentinel = f"__RLTOOL_{secrets.token_hex(12)}__"
        shell = await asyncio.create_subprocess_exec(
            "podman", "exec", "-i", name, "bash", "--noprofile", "--norc",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT)
        sess = _Session(sid, name, shell, sentinel, asyncio.Lock(), time.time())
        self._sessions[sid] = sess

        # Prime the shell: activate the env and enter the checkout once, so every
        # later turn inherits them.
        pre = f"{self.preamble}; " if self.preamble else ""
        await self._raw(sess, f"{pre}cd {shlex.quote(self.workdir)}", 120.0)

        if setup_patch:
            # Inject the bug BEFORE the agent sees anything. SWE-smith ships the
            # repo working and the dataset patch IS the bug (see rewards/swe_reward).
            path = f"/tmp/{sid}.setup.patch"
            await self._write_file(name, path, setup_patch)
            # COMMIT the injection, do not leave it in the working tree. The
            # graded artifact is `git diff`, so an uncommitted bug shows up as the
            # agent's own patch: measured on gunicorn, diff() returned exactly the
            # 2507-byte injection with zero agent edits in it. Replayed by patch
            # transfer into a fresh container that patch RE-INJECTS the bug, so
            # every rollout scores 0 regardless of what the agent did. Committing
            # makes the bugged tree HEAD, and `git diff` is then the agent's work
            # alone. -c user.* because these images have no git identity set.
            r = await self._raw(
                sess,
                f"git apply {path} && "
                f"git -c user.email=rl@local -c user.name=rl add -A && "
                f"git -c user.email=rl@local -c user.name=rl commit -q -m inject && "
                f"echo SETUP_OK",
                120.0)
            if "SETUP_OK" not in r.stdout:
                await self.close(sid)
                raise RuntimeError(f"setup patch failed: {r.stdout[-300:]}")
        return sid

    async def close(self, sid: str) -> None:
        sess = self._sessions.pop(sid, None)
        if sess is None:
            return
        sess.dead = True
        with contextlib.suppress(Exception):
            sess.proc.kill()
            await sess.proc.wait()
        p = await asyncio.create_subprocess_exec(
            "podman", "rm", "-f", sess.container,
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(p.wait(), timeout=60)

    async def close_all(self) -> None:
        await asyncio.gather(*(self.close(s) for s in list(self._sessions)),
                             return_exceptions=True)

    # ------------------------------------------------------------------- exec
    async def exec(self, sid: str, command: str,
                   timeout_s: float = DEFAULT_CMD_TIMEOUT_S) -> ExecOut:
        sess = self._sessions.get(sid)
        if sess is None or sess.dead:
            return ExecOut("[session closed]", None, False, False, 0.0)
        async with sess.lock:
            return await self._raw(sess, command, timeout_s)

    async def _raw(self, sess: _Session, command: str, timeout_s: float) -> ExecOut:
        t0 = time.time()
        if sess.proc.stdin is None or sess.proc.stdout is None:
            return ExecOut("[shell unavailable]", None, False, False, 0.0)
        try:
            # `echo <sentinel>$?` runs regardless of the command's own exit status.
            sess.proc.stdin.write(f"{command}\nprintf '%s%d\\n' {sess.sentinel} $?\n".encode())
            await sess.proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            sess.dead = True
            return ExecOut("[shell died]", None, False, False, time.time() - t0)

        buf: list[str] = []
        code: int | None = None
        timed_out = False
        try:
            while True:
                line = await asyncio.wait_for(sess.proc.stdout.readline(), timeout=timeout_s)
                if not line:
                    sess.dead = True
                    break
                text = line.decode("utf-8", "replace")
                if sess.sentinel in text:
                    tail = text.split(sess.sentinel, 1)[1].strip()
                    code = int(tail) if tail.isdigit() else None
                    break
                buf.append(text)
        except asyncio.TimeoutError:
            timed_out = True
            # The command may still be running inside the container; kill the
            # process group so the next turn is not reading its late output.
            with contextlib.suppress(Exception):
                k = await asyncio.create_subprocess_exec(
                    "podman", "exec", sess.container, "bash", "-c",
                    "pkill -9 -P 1 -f pytest || true",
                    stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
                await asyncio.wait_for(k.wait(), timeout=15)
            sess.dead = True     # the sentinel stream is now out of sync

        out = "".join(buf)
        truncated = len(out) > MAX_OUTPUT_CHARS
        if truncated:
            half = MAX_OUTPUT_CHARS // 2
            out = out[:half] + "\n...[output truncated]...\n" + out[-half:]
        return ExecOut(out, code, timed_out, truncated, time.time() - t0)

    # ------------------------------------------------------------------ helper
    async def _write_file(self, container: str, path: str, content: str) -> None:
        p = await asyncio.create_subprocess_exec(
            "podman", "exec", "-i", container, "bash", "-c", f"cat > {shlex.quote(path)}",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL)
        await asyncio.wait_for(p.communicate(content.encode()), timeout=60)

    async def diff(self, sid: str) -> str:
        """The agent's cumulative edit, as a patch. This is what gets graded.

        Grading the diff rather than the live container is deliberate: a patch can
        be replayed into a FRESH container, which defeats the whole class of
        environment tampering (conftest.py fixtures, sitecustomize.py, stubbed
        modules) that survives merely restoring the test files.
        """
        # `git add -A` FIRST. Plain `git diff` shows tracked files only, so a new
        # file the agent creates -- a new module, a helper, a conftest -- is
        # silently absent from the graded patch and the fix scores 0 for no
        # visible reason. Measured: an appended-to untracked file produced a
        # 2507-byte diff that did not contain the edit.
        # `-N` (intent-to-add) keeps the index staged-but-unchanged so the diff
        # still reads as a normal working-tree patch.
        w = shlex.quote(self.workdir)
        await self.exec(sid, f"git -C {w} add -AN", timeout_s=60)
        r = await self.exec(sid, f"git -C {w} --no-pager diff", timeout_s=60)
        return r.stdout

    @property
    def open_sessions(self) -> int:
        return len(self._sessions)

    async def reap_orphans(self, max_age_s: float = 7200.0) -> int:
        """Remove rltool containers older than max_age_s, tracked or not.

        A crashed trainer leaves containers holding disk and memory; nothing else
        will clean them up.
        """
        p = await asyncio.create_subprocess_exec(
            "podman", "ps", "--filter", "name=rltool-", "--format", "{{.Names}} {{.CreatedAt}}",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        out, _ = await p.communicate()
        live = {s.container for s in self._sessions.values()}
        n = 0
        for line in out.decode().splitlines():
            name = line.split(" ", 1)[0].strip()
            if not name or name in live:
                continue
            k = await asyncio.create_subprocess_exec(
                "podman", "rm", "-f", name,
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
            await k.wait()
            n += 1
        return n
