"""HTTP execution service, served over a UNIX domain socket.

A UDS rather than TCP is what lets this process run under systemd's
PrivateNetwork=yes: the unit has no network interfaces at all, yet the trainer on
the host can still reach it through a bind-mounted socket path. See
scripts/run_sandbox.sh.

Run:
    python -m rltool.sandbox.service --uds /run/rltool/exec.sock
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys

from fastapi import FastAPI
from pydantic import BaseModel, Field

from rltool.sandbox import runner

# Sized against the host's 16 vCPUs. Going much higher just queues in the kernel
# and inflates wall-clock latency per call; see PLAN.md section 4 (Throughput).
DEFAULT_MAX_CONCURRENCY = 32


class ExecRequest(BaseModel):
    code: str
    timeout_s: float = Field(default=runner.DEFAULT_TIMEOUT_S, ge=0.1, le=60.0)
    stdin: str = ""
    memory_mb: int = Field(default=runner.DEFAULT_MEMORY_MB, ge=64, le=8192)


class ExecResponse(BaseModel):
    stdout: str
    stderr: str
    exit_code: int | None
    timed_out: bool
    duration_s: float
    truncated: bool


def build_app(max_concurrency: int = DEFAULT_MAX_CONCURRENCY) -> FastAPI:
    app = FastAPI(title="rltool sandbox", docs_url=None, redoc_url=None)
    semaphore = asyncio.Semaphore(max_concurrency)

    @app.get("/health")
    async def health() -> dict:
        return {
            "ok": True,
            "max_concurrency": max_concurrency,
            "interpreter": sys.executable,
            "uid": os.getuid(),
            # Cheap self-report so callers can confirm the outer isolation layer
            # is actually in place rather than assuming it.
            "home_visible": os.path.exists("/home"),
        }

    @app.post("/execute", response_model=ExecResponse)
    async def execute(req: ExecRequest) -> ExecResponse:
        async with semaphore:
            result = await asyncio.to_thread(
                runner.execute,
                code=req.code,
                timeout_s=req.timeout_s,
                stdin=req.stdin,
                memory_mb=req.memory_mb,
            )
        return ExecResponse(**vars(result))

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--uds", default="/run/rltool/exec.sock")
    parser.add_argument("--max-concurrency", type=int, default=DEFAULT_MAX_CONCURRENCY)
    args = parser.parse_args()

    import uvicorn

    if os.path.exists(args.uds):
        os.unlink(args.uds)

    config = uvicorn.Config(
        build_app(args.max_concurrency),
        uds=args.uds,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)

    # uvicorn creates the socket with 0600; the trainer runs as a different uid
    # (the service is under DynamicUser), so it must be group/other reachable.
    # Directory permissions remain the real access control.
    async def _serve() -> None:
        task = asyncio.create_task(server.serve())
        while not os.path.exists(args.uds):
            await asyncio.sleep(0.02)
        os.chmod(args.uds, 0o666)
        await task

    asyncio.run(_serve())


if __name__ == "__main__":
    main()
