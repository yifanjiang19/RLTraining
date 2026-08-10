"""Containerised verifiable reward for SWE-smith tasks.

The existing code reward (`rewards/code_reward.py`) execs a function into an
in-memory module inside the 5-second sandbox. That cannot grade a repo-level
task: SWE-smith tasks need a checked-out project, its conda env, and a real
pytest run, which is minutes of setup and seconds-to-a-minute of execution.

POLARITY -- the thing to get right. SWE-smith is a bug-INJECTION corpus, the
opposite of SWE-bench's convention. The image ships the repo in its WORKING
state and the dataset's `patch` field is the bug. Verified on
oauthlib__oauthlib.1fd52536:

    pristine image        -> 25 F2P tests PASS
    after `git apply patch`-> 25 F2P tests FAIL
    after `git apply -R`   -> 25 F2P PASS, 40 P2P PASS

So the episode is: apply `patch` to break the repo, hand the agent the problem
statement, and reward it for making the tests green again. Reading `patch` as a
gold fix would hand the agent an already-correct repo and make every reward
degenerate.

REWARD is binary and all-or-nothing: every FAIL_TO_PASS test must pass AND every
PASS_TO_PASS test must still pass. Partial credit on test counts is a documented
trap for code RL -- it is not monotone in proximity to correctness and rewards
special-casing individual tests.

Isolation: rootless podman, `--network=none`, per-container cpu/memory caps, and
a hard wall-clock timeout. Nothing the model emits is executed on the host.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import shlex
from pathlib import Path

DEFAULT_TIMEOUT_S = 300.0
DEFAULT_CPUS = "2"
DEFAULT_MEMORY = "4g"
REGISTRY = "docker.io"

# Activate the image's conda env and enter the checkout. Every SWE-smith image
# verified so far uses this layout (/testbed + conda env "testbed").
_PREAMBLE = "source /opt/miniconda3/etc/profile.d/conda.sh && conda activate testbed && cd /testbed"


@dataclasses.dataclass
class SweVerdict:
    reward: float
    status: str          # ok | patch_failed | tests_failed | timeout | error
    f2p_passed: bool
    p2p_passed: bool
    detail: str = ""

    @property
    def all_passed(self) -> bool:
        return self.f2p_passed and self.p2p_passed


@dataclasses.dataclass
class SweTask:
    instance_id: str
    image_name: str
    bug_patch: str                 # the INJECTION; applied before the agent sees the repo
    fail_to_pass: list[str]
    pass_to_pass: list[str]

    @classmethod
    def from_row(cls, row) -> SweTask:
        def _lst(v):
            return json.loads(v) if isinstance(v, str) else list(v)

        return cls(
            instance_id=row["instance_id"],
            image_name=row["image_name"],
            bug_patch=row["patch"],
            fail_to_pass=_lst(row["FAIL_TO_PASS"]),
            pass_to_pass=_lst(row["PASS_TO_PASS"]),
        )


def _script(task: SweTask, solution: str, p2p_cap: int) -> str:
    """Bash run inside the container: inject bug, apply the model's patch, test."""
    f2p = " ".join(shlex.quote(t) for t in task.fail_to_pass)
    p2p = " ".join(shlex.quote(t) for t in task.pass_to_pass[:p2p_cap])
    return f"""
set -o pipefail
{_PREAMBLE}
git apply /tmp/bug.patch || {{ echo "__BUG_INJECT_FAILED__"; exit 3; }}
if ! git apply /tmp/sol.patch 2>/tmp/apply.err; then
  # A model diff that does not apply is a failure, not an error: it is the most
  # common failure mode and must score 0 rather than crash the step.
  echo "__PATCH_FAILED__"; head -c 400 /tmp/apply.err; exit 4
fi
echo "__PATCH_OK__"
python -m pytest {f2p} -q -x --no-header -p no:cacheprovider 2>&1 | tail -3
echo "__F2P_RC__=$?"
{'python -m pytest ' + p2p + ' -q --no-header -p no:cacheprovider 2>&1 | tail -3' if p2p else 'true'}
echo "__P2P_RC__=$?"
""".strip()


async def _run_one(task: SweTask, solution: str, timeout_s: float,
                   p2p_cap: int, workdir: Path, slot: int) -> SweVerdict:
    if not (solution or "").strip():
        return SweVerdict(0.0, "patch_failed", False, False, "empty solution")

    # Keyed on the batch SLOT, not just instance_id. GRPO grades G rollouts of the
    # SAME prompt in one batch, so an instance_id-only path makes all G of them
    # write bug.patch/sol.patch/run.sh to the same directory and clobber each
    # other -- every rollout in the group then gets whichever patch won the race.
    # Silent, and it corrupts exactly the within-group reward spread GRPO learns
    # from. Measured: 3 rollouts of one task all returned patch_failed while the
    # identical command run alone passed.
    d = workdir / f"{slot:06d}_{task.instance_id.replace('/', '_')[:100]}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "bug.patch").write_text(task.bug_patch)
    (d / "sol.patch").write_text(solution if solution.endswith("\n") else solution + "\n")
    (d / "run.sh").write_text(_script(task, solution, p2p_cap))

    cmd = [
        "podman", "run", "--rm", "--network=none",
        f"--cpus={DEFAULT_CPUS}", f"--memory={DEFAULT_MEMORY}", "--pids-limit=512",
        "-v", f"{d/'bug.patch'}:/tmp/bug.patch:ro,Z",
        "-v", f"{d/'sol.patch'}:/tmp/sol.patch:ro,Z",
        "-v", f"{d/'run.sh'}:/tmp/run.sh:ro,Z",
        f"{REGISTRY}/{task.image_name}", "bash", "/tmp/run.sh",
    ]
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT
        )
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            return SweVerdict(0.0, "timeout", False, False, f">{timeout_s}s")
    except Exception as exc:  # noqa: BLE001 -- infra failure must not abort the step
        return SweVerdict(0.0, "error", False, False, f"{type(exc).__name__}: {exc}"[:200])

    text = out.decode("utf-8", "replace")
    if "__BUG_INJECT_FAILED__" in text:
        # The task itself is broken, not the model's answer. Distinguished so a
        # corpus problem cannot masquerade as the policy being bad.
        return SweVerdict(0.0, "error", False, False, "bug patch did not apply")
    if "__PATCH_FAILED__" in text:
        return SweVerdict(0.0, "patch_failed", False, False, text[-200:])

    def _rc(marker: str) -> int | None:
        for line in text.splitlines():
            if line.startswith(marker):
                try:
                    return int(line.split("=", 1)[1])
                except ValueError:
                    return None
        return None

    f2p_ok = _rc("__F2P_RC__") == 0
    p2p_ok = _rc("__P2P_RC__") in (0, None) if not task.pass_to_pass[:p2p_cap] else _rc("__P2P_RC__") == 0
    reward = 1.0 if (f2p_ok and p2p_ok) else 0.0
    status = "ok" if reward else "tests_failed"
    return SweVerdict(reward, status, f2p_ok, p2p_ok, text[-200:])


async def grade_swe_batch(
    tasks: list[SweTask],
    solutions: list[str],
    concurrency: int = 16,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    p2p_cap: int = 100,
    workdir: str | Path = "/tmp/rltool-swe",
) -> list[SweVerdict]:
    """Grade a batch of (task, model patch) pairs concurrently.

    `p2p_cap` bounds the regression suite per rollout: P2P counts run to 17,847
    on this corpus and grading all of them would dominate step time. Evaluation
    should raise this; training only needs enough to catch a destructive edit.
    """
    root = Path(workdir)
    root.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(concurrency)

    async def one(t: SweTask, s: str, slot: int) -> SweVerdict:
        async with sem:
            return await _run_one(t, s, timeout_s, p2p_cap, root, slot)

    return list(await asyncio.gather(
        *(one(t, s, i) for i, (t, s) in enumerate(zip(tasks, solutions)))))
