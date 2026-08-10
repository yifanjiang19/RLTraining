"""Terminal-Bench 2 task model and official-verifier grading.

DIFFERENT SHAPE FROM SWE-BENCH. There is no patch and no gold diff: the task
image starts with an EMPTY /app and the instruction asks the agent to build
something. The graded artifact is the container's filesystem state at the end of
the episode, so grading runs in the SAME container the agent worked in -- patch
transfer is not applicable and would grade nothing.

THE VERIFIER NEEDS NETWORK. `test_sh` runs `apt-get update`, installs curl, then
`curl -LsSf https://astral.sh/uv/...` and executes pytest through `uvx`. With
--network=none every task fails at setup regardless of the agent, so the
verifier container has network. The agent phase gets network too: these images
ship an empty workdir and many tasks legitimately require fetching packages,
which is how the benchmark is meant to run.

REWARD IS WHATEVER THE OFFICIAL VERIFIER WRITES. test_sh ends with
    if [ $? -eq 0 ]; then echo 1 > /logs/verifier/reward.txt
    else echo 0 > /logs/verifier/reward.txt; fi
so we create /logs/verifier, run their script unmodified, and read that file.
We never interpret pytest output ourselves.

PROVENANCE CAVEAT: the task set is the NousResearch/terminal-bench-2 mirror on
HuggingFace (89 tasks), not a pull from harbor-framework/harbor. It carries the
same docker images, instructions and verifier scripts, but it is a mirror and
the task count should be checked against the official 2.1 release before any
number from it is called a leaderboard result.
"""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import io
import tarfile
import tempfile
from pathlib import Path

REGISTRY = "docker.io"
WORKDIR = "/app"
DEFAULT_CPUS = "4"
DEFAULT_MEMORY = "8g"


@dataclasses.dataclass
class TbTask:
    task_name: str
    instruction: str
    image: str
    category: str
    difficulty: str
    agent_timeout_s: float
    test_timeout_s: float
    tests_tar_b64: str

    @staticmethod
    def from_row(row) -> "TbTask":
        return TbTask(
            task_name=row["task_name"],
            instruction=str(row["instruction"] or ""),
            image=str(row["docker_image"]),
            category=str(row.get("category") or ""),
            difficulty=str(row.get("difficulty") or ""),
            agent_timeout_s=float(row.get("agent_timeout_sec") or 900.0),
            test_timeout_s=float(row.get("test_timeout_sec") or 900.0),
            tests_tar_b64=row["tests_tar"],
        )

    def write_tests(self, dest: Path) -> list[str]:
        """Unpack tests_tar (base64 gzip tar) into `dest`. Returns member names."""
        raw = base64.b64decode(self.tests_tar_b64)
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
            tf.extractall(dest)          # noqa: S202 - official benchmark payload
            return tf.getnames()


# The agent-facing task statement. Terminal-Bench's own Terminus prompt is a JSON
# protocol over raw tmux panes with no system role; our policy has never emitted
# that format and would score 0 for parse reasons alone. We therefore keep the
# instruction verbatim and wrap it in the bash protocol the policy was trained
# on. This is a documented deviation, not a leaderboard-equivalent scaffold --
# see WRITEUP when reporting.
TASK_TEMPLATE = """You are working in a Linux shell. Your working directory is {workdir}.

<task>
{instruction}
</task>

Complete the task by creating and editing files in {workdir}. Your work is graded
by running a test suite against the final state of the filesystem, so leave your
solution in place on disk."""


def build_task_prompt(task: TbTask) -> str:
    return TASK_TEMPLATE.format(workdir=WORKDIR, instruction=task.instruction)


@dataclasses.dataclass
class TbVerdict:
    reward: float
    status: str            # solved | failed | verifier_error | timeout
    detail: str = ""


_VERIFY_SH = r"""
set +e
mkdir -p /logs/verifier /tests
cp /mnt/tests/* /tests/ 2>/dev/null
chmod +x /tests/test.sh 2>/dev/null
cd {workdir}
bash /tests/test.sh > /logs/verifier/stdout.txt 2>&1
echo "__VERIFIER_RC__=$?"
cp -r /logs/verifier/. /mnt/out/ 2>/dev/null
"""


async def grade_in_container(container: str, task: TbTask,
                             timeout_s: float | None = None) -> TbVerdict:
    """Run the official verifier inside the agent's own container."""
    timeout_s = timeout_s or (task.test_timeout_s + 300.0)
    with tempfile.TemporaryDirectory(prefix="tb2_") as td:
        d = Path(td)
        tests, out = d / "tests", d / "out"
        tests.mkdir(); out.mkdir()
        task.write_tests(tests)
        (d / "verify.sh").write_text(_VERIFY_SH.format(workdir=WORKDIR))

        # podman cp rather than -v: the container is already running.
        for src, dst in [(tests, "/mnt/tests"), (out, "/mnt/out")]:
            await _run(["podman", "exec", container, "mkdir", "-p", dst], 60)
        await _run(["podman", "cp", f"{tests}/.", f"{container}:/mnt/tests"], 120)
        await _run(["podman", "cp", str(d / "verify.sh"), f"{container}:/tmp/verify.sh"], 60)

        rc, text = await _run(["podman", "exec", container, "bash", "/tmp/verify.sh"],
                              timeout_s)
        if rc is None:
            return TbVerdict(0.0, "timeout", "verifier exceeded timeout")
        # reward.txt is authoritative; the verifier writes it either way.
        rc2, reward_txt = await _run(
            ["podman", "exec", container, "cat", "/logs/verifier/reward.txt"], 60)
        val = (reward_txt or "").strip()
        if val == "1":
            return TbVerdict(1.0, "solved")
        if val == "0":
            return TbVerdict(0.0, "failed", text[-400:])
        return TbVerdict(0.0, "verifier_error", f"no reward.txt; {text[-400:]}")


async def _run(cmd: list[str], timeout_s: float) -> tuple[int | None, str]:
    try:
        p = await asyncio.create_subprocess_exec(
            *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        out, _ = await asyncio.wait_for(p.communicate(), timeout=timeout_s)
        return p.returncode, out.decode("utf-8", "replace")
    except asyncio.TimeoutError:
        return None, ""
