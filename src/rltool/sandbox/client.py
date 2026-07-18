"""Client for the sandbox service.

Everything that executes untrusted code goes through here — both the model's
tool calls during rollout and the unit-test verification used for rewards. There
is deliberately only one execution path, so the security tests cover both.

The client is transport-agnostic about which isolation mechanism is in use
(systemd unit, container, or a bare local service for unit tests); it only knows
about the socket path. That is what keeps tests/test_sandbox_security.py valid
regardless of how the service is launched.
"""

from __future__ import annotations

import asyncio
import dataclasses
import os
from typing import Any

import httpx

DEFAULT_UDS = os.environ.get("RLTOOL_SANDBOX_UDS", "/run/rltool/exec.sock")
DEFAULT_CLIENT_CONCURRENCY = 32
_BASE_URL = "http://sandbox"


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

    def summary(self, limit: int = 1500) -> str:
        """Render for feeding back into the model's context.

        Truncation happens here as well as in the runner: the runner caps what it
        reads from disk (64KB), this caps what enters the prompt. Long tool output
        otherwise crowds out the model's own reasoning tokens.
        """
        if self.timed_out:
            return f"[timed out after {self.duration_s:.1f}s]"
        parts = []
        if self.stdout:
            parts.append(self.stdout.rstrip())
        if self.stderr:
            parts.append(f"[stderr]\n{self.stderr.rstrip()}")
        text = "\n".join(parts) if parts else "[no output]"
        if len(text) > limit:
            text = text[:limit] + f"\n... [truncated, {len(text)} chars total]"
        return text


class SandboxClient:
    def __init__(
        self,
        uds: str = DEFAULT_UDS,
        concurrency: int = DEFAULT_CLIENT_CONCURRENCY,
        request_timeout_s: float = 120.0,
        retries: int = 2,
    ) -> None:
        self.uds = uds
        self.retries = retries
        self.concurrency = concurrency
        self.request_timeout_s = request_timeout_s
        # Both the semaphore and httpx's connection pool bind to the event loop
        # that created them. One client instance is shared by the rollout loop
        # (a dedicated background loop) and the reward path (asyncio.run), so
        # eager construction raises "bound to a different event loop" the moment
        # the second caller touches it. Build per-loop instead.
        self._per_loop: dict[Any, tuple[asyncio.Semaphore, httpx.AsyncClient]] = {}

    def _bind(self) -> tuple[asyncio.Semaphore, httpx.AsyncClient]:
        loop = asyncio.get_running_loop()
        bound = self._per_loop.get(loop)
        if bound is None:
            bound = (
                asyncio.Semaphore(self.concurrency),
                httpx.AsyncClient(
                    transport=httpx.AsyncHTTPTransport(uds=self.uds, retries=0),
                    base_url=_BASE_URL,
                    timeout=self.request_timeout_s,
                ),
            )
            self._per_loop[loop] = bound
        return bound

    async def health(self) -> dict:
        _, client = self._bind()
        response = await client.get("/health")
        response.raise_for_status()
        return response.json()

    async def execute(
        self,
        code: str,
        timeout_s: float = 5.0,
        stdin: str = "",
        memory_mb: int = 2048,
    ) -> ExecResult:
        payload = {
            "code": code,
            "timeout_s": timeout_s,
            "stdin": stdin,
            "memory_mb": memory_mb,
        }
        last_error: Exception | None = None
        semaphore, client = self._bind()
        async with semaphore:
            for attempt in range(self.retries + 1):
                try:
                    response = await client.post("/execute", json=payload)
                    response.raise_for_status()
                    return ExecResult(**response.json())
                except (httpx.HTTPError, OSError) as exc:
                    last_error = exc
                    if attempt < self.retries:
                        await asyncio.sleep(0.5 * (attempt + 1))

        # A transport failure is an infrastructure problem, not a model failure.
        # Surface it as a non-zero result rather than raising, so one flaky call
        # cannot abort an entire training step -- but make it visibly distinct
        # from ordinary model error output.
        return ExecResult(
            stdout="",
            stderr=f"[sandbox unavailable: {type(last_error).__name__}: {last_error}]",
            exit_code=None,
            timed_out=False,
            duration_s=0.0,
            truncated=False,
        )

    async def execute_many(self, codes: list[str], **kwargs) -> list[ExecResult]:
        return await asyncio.gather(*(self.execute(c, **kwargs) for c in codes))

    async def aclose(self) -> None:
        loop = asyncio.get_running_loop()
        bound = self._per_loop.pop(loop, None)
        if bound is not None:
            await bound[1].aclose()


def execute_sync(code: str, uds: str = DEFAULT_UDS, **kwargs) -> ExecResult:
    """Blocking one-shot helper for scripts and tests."""

    async def _run() -> ExecResult:
        client = SandboxClient(uds=uds)
        try:
            return await client.execute(code, **kwargs)
        finally:
            await client.aclose()

    return asyncio.run(_run())
