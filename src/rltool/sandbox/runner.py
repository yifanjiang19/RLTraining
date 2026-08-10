"""Execute untrusted, model-generated Python under hard resource limits.

This module is the innermost layer of a two-layer sandbox. The outer layer is a
systemd transient unit (see scripts/run_sandbox.sh) providing PrivateNetwork,
ProtectHome, ProtectSystem=strict and a DynamicUser. This layer adds per-execution
limits so that one hostile program cannot take down the service itself.

Design notes:

* stdout/stderr are redirected to *files*, not pipes. A pipe plus communicate()
  would read an unbounded "print bomb" into the service's memory; a file is capped
  by RLIMIT_FSIZE and we then read back only the head.
* The child gets its own session (setsid) so a timeout can kill the whole process
  group, not just the direct child. Model code that spawns helpers must not survive.
* The environment is rebuilt from scratch rather than inherited, so credentials in
  the parent environment (HF_TOKEN, AWS_*, ...) are never visible to model code.
* RLIMIT_AS is deliberately generous enough for numpy/sympy but far below host RAM.
"""

from __future__ import annotations

import dataclasses
import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time

DEFAULT_TIMEOUT_S = 5.0
DEFAULT_MEMORY_MB = 2048
MAX_OUTPUT_BYTES = 64 * 1024
FSIZE_LIMIT_BYTES = 10 * 1024 * 1024
NOFILE_LIMIT = 64
NPROC_LIMIT = 64

# Exit code the shell convention uses for "killed by signal N".
_SIGKILL_EXIT = -signal.SIGKILL


@dataclasses.dataclass
class ExecResult:
    stdout: str
    stderr: str
    exit_code: int | None
    timed_out: bool
    duration_s: float
    truncated: bool

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out


def _apply_limits(cpu_seconds: int, memory_bytes: int):
    """Return a preexec_fn applying rlimits in the forked child before exec."""

    def _preexec() -> None:
        # New session => new process group, so we can kill descendants as a unit.
        os.setsid()
        # Hard CPU cap. The kernel sends SIGKILL at the hard limit, which catches
        # busy loops that ignore our wall-clock timer.
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
        resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
        resource.setrlimit(resource.RLIMIT_FSIZE, (FSIZE_LIMIT_BYTES, FSIZE_LIMIT_BYTES))
        resource.setrlimit(resource.RLIMIT_NOFILE, (NOFILE_LIMIT, NOFILE_LIMIT))
        # Blunts fork bombs. Effective because the service runs under a dedicated
        # (DynamicUser) uid, so the limit is not shared with the training process.
        resource.setrlimit(resource.RLIMIT_NPROC, (NPROC_LIMIT, NPROC_LIMIT))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    return _preexec


def _clean_env(workdir: str) -> dict[str, str]:
    """Build a minimal environment. Never inherit the parent's."""
    return {
        "PATH": "/usr/bin:/bin",
        "HOME": workdir,
        "TMPDIR": workdir,
        "LC_ALL": "C.UTF-8",
        "LANG": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        # Keep model code from importing anything outside the stdlib + installed env.
        "PYTHONNOUSERSITE": "1",
        # Pin every BLAS/OpenMP backend to one thread. OpenBLAS otherwise sizes its
        # thread pool to the CPU count (224 on this host) and reserves one memory
        # buffer per thread; those reservations overflow RLIMIT_AS and numpy dies at
        # import with "OpenBLAS error: Memory allocation still failed after 10
        # retries" -- an L25-class silent failure that zeros the reward of every
        # task touching numpy/pandas/sklearn. Single-threaded is also correct under
        # the service's concurrency: N concurrent execs each spawning a full
        # core-count pool would oversubscribe the host by orders of magnitude.
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
    }


def _read_head(path: str, limit: int = MAX_OUTPUT_BYTES) -> tuple[str, bool]:
    try:
        with open(path, "rb") as fh:
            data = fh.read(limit + 1)
    except OSError:
        return "", False
    truncated = len(data) > limit
    return data[:limit].decode("utf-8", errors="replace"), truncated


def execute(
    code: str,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    stdin: str = "",
    memory_mb: int = DEFAULT_MEMORY_MB,
    interpreter: str | None = None,
) -> ExecResult:
    """Run `code` as an untrusted Python program and capture its output."""
    interpreter = interpreter or sys.executable
    workdir = tempfile.mkdtemp(prefix="rltool-exec-")
    started = time.monotonic()
    proc: subprocess.Popen | None = None

    try:
        script_path = os.path.join(workdir, "program.py")
        with open(script_path, "w", encoding="utf-8") as fh:
            fh.write(code)

        out_path = os.path.join(workdir, ".stdout")
        err_path = os.path.join(workdir, ".stderr")

        # CPU limit is granted one extra second over the wall clock so that the
        # wall-clock timer normally fires first and we can report timed_out=True.
        cpu_seconds = max(1, int(timeout_s) + 1)

        with open(out_path, "wb") as out_fh, open(err_path, "wb") as err_fh:
            proc = subprocess.Popen(
                [interpreter, "-I", "-B", script_path],
                cwd=workdir,
                env=_clean_env(workdir),
                stdin=subprocess.PIPE,
                stdout=out_fh,
                stderr=err_fh,
                preexec_fn=_apply_limits(cpu_seconds, memory_mb * 1024 * 1024),
                close_fds=True,
            )

            timed_out = False
            try:
                proc.communicate(input=stdin.encode("utf-8"), timeout=timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                _kill_group(proc)
                try:
                    proc.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    pass

        duration = time.monotonic() - started
        stdout, out_trunc = _read_head(out_path)
        stderr, err_trunc = _read_head(err_path)

        return ExecResult(
            stdout=stdout,
            stderr=stderr,
            exit_code=proc.returncode,
            timed_out=timed_out,
            duration_s=duration,
            truncated=out_trunc or err_trunc,
        )
    finally:
        if proc is not None and proc.poll() is None:
            _kill_group(proc)
        shutil.rmtree(workdir, ignore_errors=True)


def _kill_group(proc: subprocess.Popen) -> None:
    """SIGKILL the child's entire process group; fall back to the child alone."""
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        try:
            proc.kill()
        except ProcessLookupError:
            pass
