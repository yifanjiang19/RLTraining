"""SWE-bench Pro task model and official-grading wrapper.

WHY THIS DEFERS TO THE UPSTREAM SCRIPTS. SWE-bench Pro spans four languages
(go 280, python 266, js 165, ts 20 of 731). Each repo needs its own test
invocation -- qutebrowser wants Xvfb + `dbus-run-session -- pytest`, the Go
repos want `go test -run`, NodeBB wants mocha through a grunt wrapper. Writing
our own runner would silently mis-grade whole repos, so every instance is graded
by the exact `run_scripts/<instance_id>/run_script.sh` and `parser.py` that ship
in scaleapi/SWE-bench_Pro-os (vendored under vendor/). We supply only the
container, the patch, and the pass/fail comparison.

THE PARSER RUNS ON THE HOST, NOT IN THE CONTAINER. parser.py needs Python 3, and
the Go and JS images do not have it. The container writes raw stdout/stderr into
a bind-mounted host directory; we parse there with the env interpreter.

TEST FILES ARE RESTORED AFTER THE MODEL PATCH. `before_repo_set_cmd` ends with
`git checkout <fix_sha> -- <test files>`, which is what makes FAIL_TO_PASS fail
at base. We re-run that line AFTER applying the agent's diff, so an agent that
edits a test file gains nothing -- the same protection SWE-agent's `submit` gets
from `git apply -R /root/test.patch`. Without it a binary test-based reward is
trivially hackable (see rewards/swe_reward.py, which still has this hole).

REWARD IS ALL-OR-NOTHING: every FAIL_TO_PASS must end PASSED and every
PASS_TO_PASS must still be PASSED, matching the official harness.
"""

from __future__ import annotations

import ast
import asyncio
import dataclasses
import json
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

REGISTRY = "docker.io"
IMAGE_PREFIX = "jefzda/sweap-images"
REPO_DIR = "/app"
VENDOR = Path(__file__).resolve().parents[3] / "vendor" / "SWE-bench_Pro-os"
DEFAULT_CPUS = "4"
DEFAULT_MEMORY = "8g"


def _lst(v, _depth: int = 0) -> list[str]:
    """Parse a dataset list column.

    THE ENCODING IS NOT CONSISTENT ACROSS ROWS. Some rows store proper JSON
    (`["a", "b"]`), others store a Python repr (`['a', 'b']`), and some are
    doubly encoded -- a JSON string whose content is itself a list literal.
    A json-only parse silently degrades the Python-repr rows to ONE element
    holding the whole bracketed string, which then matches no test name, so
    FAIL_TO_PASS reads 0/1 and even a gold patch scores 0. Measured: gold-patch
    replay failed on 3/3 instances until this was fixed, while the tests
    themselves had all passed.
    """
    if v is None:
        return []
    if not isinstance(v, str):
        return [str(x) for x in v]
    s = v.strip()
    if not s:
        return []
    for parse in (json.loads, ast.literal_eval):
        try:
            out = parse(s)
        except (ValueError, SyntaxError):
            continue
        if isinstance(out, (list, tuple)):
            return [str(x) for x in out]
        if isinstance(out, str) and _depth < 2:      # doubly encoded
            return _lst(out, _depth + 1)
    return [s]


@dataclasses.dataclass
class SwebpTask:
    instance_id: str
    repo: str
    language: str
    image: str
    problem_statement: str
    requirements: str
    interface: str
    before_repo_set_cmd: str
    test_files: list[str]
    fail_to_pass: list[str]
    pass_to_pass: list[str]

    @staticmethod
    def from_row(row) -> "SwebpTask":
        return SwebpTask(
            instance_id=row["instance_id"],
            repo=row["repo"],
            language=row["repo_language"],
            image=f"{IMAGE_PREFIX}:{row['dockerhub_tag']}",
            problem_statement=str(row["problem_statement"] or ""),
            requirements=str(row.get("requirements") or ""),
            interface=str(row.get("interface") or ""),
            before_repo_set_cmd=str(row["before_repo_set_cmd"] or ""),
            test_files=_lst(row.get("selected_test_files_to_run")),
            fail_to_pass=_lst(row["fail_to_pass"]),
            pass_to_pass=_lst(row["pass_to_pass"]),
        )

    @property
    def run_dir(self) -> Path:
        return VENDOR / "run_scripts" / self.instance_id

    def has_scripts(self) -> bool:
        return (self.run_dir / "run_script.sh").is_file() and (self.run_dir / "parser.py").is_file()

    def restore_tests_cmd(self) -> str:
        """The `git checkout <sha> -- <test files>` lines from the setup command.

        These are what put the *post-fix* tests into a *pre-fix* tree. Re-running
        them after the agent's patch reverts any edit the agent made to a test.
        """
        return "\n".join(
            ln.strip() for ln in self.before_repo_set_cmd.splitlines()
            if re.search(r"git\s+checkout\s+\S+\s+--\s+", ln)
        )


# --------------------------------------------------------------------- prompt
# Verbatim from the official leaderboard scaffold
# (scaleapi/SWE-agent:scale-customizations, config/tool_use.yaml), with
# {{working_dir}} bound to /app. `requirements` and `interface` are already
# f-string-concatenated into problem_statement upstream by
# helper_code/create_problem_statement.py, so we only append them when the
# dataset kept them in separate columns and they are not already present.
INSTANCE_TEMPLATE = """<uploaded_files>
{working_dir}
</uploaded_files>
I've uploaded a code repository in the directory {working_dir}. Consider the following PR description:

<pr_description>
{problem_statement}
</pr_description>

Can you help me implement the necessary changes to the repository so that the requirements specified in the <pr_description> are met?
I've already taken care of all changes to any of the test files described in the <pr_description>. This means you DON'T have to modify the testing logic or any of the tests in any way!
Your task is to make the minimal changes to non-tests files in the {working_dir} directory to ensure the <pr_description> is satisfied.
Follow these steps to resolve the issue:
1. As a first step, it might be a good idea to find and read code relevant to the <pr_description>
2. Create a script to reproduce the error and execute it with `python <filename.py>` using the bash tool, to confirm the error
3. Edit the source code of the repo to resolve the issue
4. Rerun your reproduce script and confirm that the error is fixed!
5. Think about edgecases and make sure your fix handles them as well
Your thinking should be thorough and so it's fine if it's very long."""


def build_task_prompt(task: SwebpTask) -> str:
    ps = task.problem_statement
    if task.requirements and task.requirements not in ps:
        ps += f"\n\nRequirements:\n{task.requirements}"
    if task.interface and task.interface not in ps:
        ps += f"\n\nNew interfaces introduced:\n{task.interface}"
    return INSTANCE_TEMPLATE.format(working_dir=REPO_DIR, problem_statement=ps)


# -------------------------------------------------------------------- grading
@dataclasses.dataclass
class SwebpVerdict:
    reward: float
    status: str            # resolved | tests_failed | patch_failed | no_patch | error
    f2p_passed: int
    f2p_total: int
    p2p_passed: int
    p2p_total: int
    detail: str = ""


_GRADE_SH = r"""
set -o pipefail
cd {repo}
{setup}
if [ -s /tmp/model.patch ]; then
  git apply --verbose /tmp/model.patch 2>/tmp/apply.err || \
  git apply -p0 /tmp/model.patch 2>>/tmp/apply.err || {{
      echo "__PATCH_FAILED__"; head -c 600 /tmp/apply.err; exit 4; }}
fi
echo "__PATCH_OK__"
# Restore the post-fix test files AFTER the model patch: an agent edit to a test
# must not count. Mirrors SWE-agent submit's `git apply -R test.patch`.
{restore}
bash /tmp/run_script.sh {tests} > /tmp/res/stdout.txt 2> /tmp/res/stderr.txt
echo "__TESTS_RC__=$?"
"""


async def grade(task: SwebpTask, diff: str, timeout_s: float = 2400.0) -> SwebpVerdict:
    """Replay `diff` into a fresh container and run the official tests."""
    if not (diff or "").strip():
        return SwebpVerdict(0.0, "no_patch", 0, len(task.fail_to_pass), 0,
                            len(task.pass_to_pass), "empty diff")
    if not task.has_scripts():
        return SwebpVerdict(0.0, "error", 0, len(task.fail_to_pass), 0,
                            len(task.pass_to_pass), "no official run_script for instance")

    with tempfile.TemporaryDirectory(prefix="swebp_") as td:
        d = Path(td)
        (d / "res").mkdir()
        (d / "model.patch").write_text(diff if diff.endswith("\n") else diff + "\n")
        script = _GRADE_SH.format(
            repo=shlex.quote(REPO_DIR),
            setup=task.before_repo_set_cmd,
            restore=task.restore_tests_cmd(),
            tests=shlex.quote(",".join(task.test_files)) if task.test_files else "",
        )
        (d / "grade.sh").write_text(script)

        cmd = [
            "podman", "run", "--rm", "--network=none", "--entrypoint=",
            f"--cpus={DEFAULT_CPUS}", f"--memory={DEFAULT_MEMORY}", "--pids-limit=2048",
            "-v", f"{d/'model.patch'}:/tmp/model.patch:ro,Z",
            "-v", f"{d/'grade.sh'}:/tmp/grade.sh:ro,Z",
            "-v", f"{task.run_dir/'run_script.sh'}:/tmp/run_script.sh:ro,Z",
            "-v", f"{d/'res'}:/tmp/res:Z",
            f"{REGISTRY}/{task.image}", "bash", "/tmp/grade.sh",
        ]
        # RETRY CONTAINER CREATION. Rootless podman fails with
        #   "container creation timeout: internal libpod error"
        # when the box is loaded -- measured at load average 448 with concurrent
        # image pulls and apt-get installs running in other containers. That is a
        # transient infrastructure failure, not a wrong answer, and scoring it 0
        # would silently deflate the benchmark. Retry with backoff and only then
        # give up, reporting `error` (excluded from the score) rather than 0.
        text = ""
        for attempt in range(4):
            try:
                p = await asyncio.create_subprocess_exec(
                    *cmd, stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT)
                out, _ = await asyncio.wait_for(p.communicate(), timeout=timeout_s)
            except asyncio.TimeoutError:
                return SwebpVerdict(0.0, "error", 0, len(task.fail_to_pass), 0,
                                    len(task.pass_to_pass), "grading timed out")
            text = out.decode("utf-8", "replace")
            transient = ("container creation timeout" in text
                         or "internal libpod error" in text
                         or "cannot re-exec process" in text)
            if not transient:
                break
            await asyncio.sleep(20 * (attempt + 1))
        else:
            return SwebpVerdict(0.0, "error", 0, len(task.fail_to_pass), 0,
                                len(task.pass_to_pass),
                                f"podman unavailable after 4 tries: {text[-200:]}")
        if "__PATCH_FAILED__" in text:
            return SwebpVerdict(0.0, "patch_failed", 0, len(task.fail_to_pass), 0,
                                len(task.pass_to_pass), text[-400:])

        so, se = d / "res" / "stdout.txt", d / "res" / "stderr.txt"
        if not so.exists():
            return SwebpVerdict(0.0, "error", 0, len(task.fail_to_pass), 0,
                                len(task.pass_to_pass), f"no test output; {text[-300:]}")
        se.touch(exist_ok=True)
        outj = d / "res" / "parsed.json"
        try:
            subprocess.run([sys.executable, str(task.run_dir / "parser.py"),
                            str(so), str(se), str(outj)],
                           check=True, capture_output=True, timeout=300)
            parsed = json.loads(outj.read_text())
        except Exception as exc:                                  # noqa: BLE001
            return SwebpVerdict(0.0, "error", 0, len(task.fail_to_pass), 0,
                                len(task.pass_to_pass), f"parser failed: {exc}")

        status = {t["name"]: t["status"] for t in parsed.get("tests", [])}
        f2p_ok = sum(1 for t in task.fail_to_pass if status.get(t) == "PASSED")
        p2p_ok = sum(1 for t in task.pass_to_pass if status.get(t) == "PASSED")
        resolved = (f2p_ok == len(task.fail_to_pass) and p2p_ok == len(task.pass_to_pass))
        return SwebpVerdict(
            1.0 if resolved else 0.0,
            "resolved" if resolved else "tests_failed",
            f2p_ok, len(task.fail_to_pass), p2p_ok, len(task.pass_to_pass),
            "" if resolved else f"f2p {f2p_ok}/{len(task.fail_to_pass)} "
                                f"p2p {p2p_ok}/{len(task.pass_to_pass)}",
        )
