"""Verifiable reward for code: run hidden unit tests against the model's function.

Tests execute *in the sandbox*, through the same client the model's own tool calls
use. There is one execution path, so the security tests cover verification too.

The harness is deliberately in-memory: the model's code is exec'd into a module
object registered as `solution` in sys.modules, rather than written to solution.py
on disk. Nothing for the model's code to open, inspect, or rewrite between its own
definition and the grading run. Model stdout is captured during both phases so a
chatty solution cannot forge the verdict line.

Three test shapes are supported by one harness:

  pytest  KodCode        `from solution import fn` + def test_*() functions
  asserts MBPP           a list of bare assert statements
  check   HumanEval      def check(candidate) called with the entry point

Scoring is binary (all tests pass, or zero). Partial credit rewards solutions that
special-case the easy tests, which is the degenerate policy this reward exists to
avoid.
"""

from __future__ import annotations

import dataclasses
import json

from rltool.sandbox.client import SandboxClient
from rltool.tools.protocol import extract_imports

VERDICT_MARKER = "__RLTOOL_VERDICT__"
DEFAULT_TEST_TIMEOUT_S = 15.0


@dataclasses.dataclass
class CodeTask:
    """Normalized representation of a coding problem from any source dataset."""

    task_id: str
    prompt: str
    test_kind: str  # "pytest" | "asserts" | "check"
    test_payload: str | list[str]
    entry_point: str | None = None
    signature: str | None = None

    def __post_init__(self) -> None:
        if self.test_kind not in ("pytest", "asserts", "check"):
            raise ValueError(f"unknown test_kind {self.test_kind!r}")
        if self.test_kind == "check" and not self.entry_point:
            raise ValueError("check-style tests require an entry_point")


def split_tests(task: "CodeTask", n_public: int = 1) -> tuple["CodeTask", "CodeTask"]:
    """Split a task's tests into a public subset and a held-out remainder.

    The public subset is shown to the model as execution feedback so it can repair
    its solution; the remainder is what the reward is computed on and is never
    shown. Without that separation the loop is self-defeating: assertion messages
    contain the test case and its expected value, so feeding back failures from the
    grading tests is showing the grading key, and the policy learns to special-case
    it rather than to write the function.

    The split is deterministic (first n_public), not random, so a problem always
    presents the same public test -- otherwise the reward would depend on which
    tests happened to be hidden on a given rollout.

    Returns (public, heldout). If a task has too few tests to split, the public
    half is empty and the whole set stays held out: no feedback, but the reward
    remains sound.
    """
    import copy
    import re

    public = copy.deepcopy(task)
    heldout = copy.deepcopy(task)

    if task.test_kind == "asserts":
        stmts = task.test_payload if isinstance(task.test_payload, list) else []
        if len(stmts) <= n_public:
            public.test_payload, heldout.test_payload = [], stmts
        else:
            public.test_payload = stmts[:n_public]
            heldout.test_payload = stmts[n_public:]

    elif task.test_kind == "pytest":
        # Split on `def test_*` boundaries, keeping any shared preamble (imports,
        # fixtures) in both halves so each runs standalone.
        text = str(task.test_payload)
        parts = re.split(r"(?m)^(?=def test_)", text)
        header = parts[0] if parts and not parts[0].startswith("def test_") else ""
        fns = [p for p in parts if p.startswith("def test_")]
        if len(fns) <= n_public:
            public.test_payload, heldout.test_payload = "", text
        else:
            public.test_payload = header + "".join(fns[:n_public])
            heldout.test_payload = header + "".join(fns[n_public:])

    elif task.test_kind == "check":
        # A single check(candidate) body of asserts; split the assert lines.
        text = str(task.test_payload)
        lines = text.splitlines()
        idx = [i for i, l in enumerate(lines) if re.match(r"\s*assert ", l)]
        if len(idx) <= n_public:
            public.test_payload, heldout.test_payload = "", text
        else:
            keep = set(idx[:n_public])
            drop = set(idx[n_public:])
            public.test_payload = "\n".join(
                l for i, l in enumerate(lines) if i not in drop)
            heldout.test_payload = "\n".join(
                l for i, l in enumerate(lines) if i not in keep)

    return public, heldout


@dataclasses.dataclass
class CodeVerdict:
    passed: int
    total: int
    status: str
    detail: str = ""

    @property
    def all_passed(self) -> bool:
        return self.status == "ok" and self.total > 0 and self.passed == self.total

    @property
    def reward(self) -> float:
        return 1.0 if self.all_passed else 0.0


_HARNESS = '''
import sys, json, types, io, contextlib, traceback

MODEL_CODE = {model_code!r}
TEST_KIND = {test_kind!r}
TEST_PAYLOAD = {test_payload!r}
ENTRY_POINT = {entry_point!r}
MARKER = {marker!r}

_real_stdout = sys.stdout

def emit(**kw):
    sys.stdout = _real_stdout
    sys.stdout.write(MARKER + json.dumps(kw) + "\\n")
    sys.stdout.flush()
    sys.exit(0)

def short(exc):
    return (type(exc).__name__ + ": " + str(exc))[:200]

_sink = io.StringIO()

# --- phase 1: define the model's code as module `solution` -------------------
solution = types.ModuleType("solution")
solution.__dict__["__name__"] = "solution"
try:
    with contextlib.redirect_stdout(_sink), contextlib.redirect_stderr(_sink):
        exec(compile(MODEL_CODE, "solution.py", "exec"), solution.__dict__)
except BaseException as exc:
    emit(status="model_error", passed=0, total=0, detail=short(exc))

sys.modules["solution"] = solution

# --- phase 2: run the tests --------------------------------------------------
try:
    if TEST_KIND == "pytest":
        ns = {{"__name__": "test_solution"}}
        with contextlib.redirect_stdout(_sink), contextlib.redirect_stderr(_sink):
            exec(compile(TEST_PAYLOAD, "test_solution.py", "exec"), ns)
        names = sorted(k for k, v in ns.items() if k.startswith("test_") and callable(v))
        if not names:
            emit(status="no_tests", passed=0, total=0, detail="no test_* functions found")
        passed, failures = 0, []
        for name in names:
            try:
                with contextlib.redirect_stdout(_sink), contextlib.redirect_stderr(_sink):
                    ns[name]()
                passed += 1
            except BaseException as exc:
                failures.append(name + " -> " + short(exc))
        emit(status="ok", passed=passed, total=len(names), detail=" | ".join(failures[:3]))

    elif TEST_KIND == "asserts":
        stmts = TEST_PAYLOAD if isinstance(TEST_PAYLOAD, list) else json.loads(TEST_PAYLOAD)
        ns = dict(solution.__dict__)
        passed, failures = 0, []
        for stmt in stmts:
            try:
                with contextlib.redirect_stdout(_sink), contextlib.redirect_stderr(_sink):
                    exec(stmt, ns)
                passed += 1
            except BaseException as exc:
                failures.append(short(exc))
        emit(status="ok", passed=passed, total=len(stmts), detail=" | ".join(failures[:3]))

    elif TEST_KIND == "check":
        candidate = solution.__dict__.get(ENTRY_POINT)
        if candidate is None:
            emit(status="model_error", passed=0, total=1,
                 detail="entry point '" + str(ENTRY_POINT) + "' not defined")
        ns = dict(solution.__dict__)
        with contextlib.redirect_stdout(_sink), contextlib.redirect_stderr(_sink):
            exec(compile(TEST_PAYLOAD, "check.py", "exec"), ns)
        checker = ns.get("check")
        if checker is None:
            emit(status="no_tests", passed=0, total=0, detail="no check() defined")
        # emit() is kept outside the try: it exits via SystemExit, which an
        # enclosing `except BaseException` would otherwise swallow and rewrite.
        try:
            with contextlib.redirect_stdout(_sink), contextlib.redirect_stderr(_sink):
                checker(candidate)
            _passed, _detail = 1, ""
        except BaseException as exc:
            _passed, _detail = 0, short(exc)
        emit(status="ok", passed=_passed, total=1, detail=_detail)
    else:
        emit(status="harness_error", passed=0, total=0, detail="bad kind " + str(TEST_KIND))
except SystemExit:
    # emit() exits by design. Without this clause the SystemExit is caught below
    # and overwritten with a harness_error, clobbering the real verdict.
    raise
except BaseException as exc:
    emit(status="harness_error", passed=0, total=0, detail=short(exc))
'''


def build_harness(task: CodeTask, model_code: str) -> str:
    # Same restoration as tool execution: a <solution> carrying `List[float]` in
    # its signature without the import fails here for the identical reason.
    # Derived from the task's own prompt, so MBPP (no imports) gets nothing.
    return _HARNESS.format(
        model_code=extract_imports(task.prompt) + model_code,
        test_kind=task.test_kind,
        test_payload=task.test_payload,
        entry_point=task.entry_point,
        marker=VERDICT_MARKER,
    )


def _parse_verdict(stdout: str) -> CodeVerdict | None:
    for line in reversed(stdout.splitlines()):
        if VERDICT_MARKER in line:
            payload = line[line.index(VERDICT_MARKER) + len(VERDICT_MARKER) :]
            try:
                data = json.loads(payload)
            except json.JSONDecodeError:
                return None
            return CodeVerdict(
                passed=int(data.get("passed", 0)),
                total=int(data.get("total", 0)),
                status=str(data.get("status", "unknown")),
                detail=str(data.get("detail", "")),
            )
    return None


async def grade_code(
    sandbox: SandboxClient,
    task: CodeTask,
    model_code: str | None,
    timeout_s: float = DEFAULT_TEST_TIMEOUT_S,
) -> CodeVerdict:
    if not model_code or not model_code.strip():
        return CodeVerdict(0, 0, "no_answer", "model produced no code block")

    result = await sandbox.execute(
        build_harness(task, model_code), timeout_s=timeout_s
    )
    if result.timed_out:
        return CodeVerdict(0, 0, "timeout", f"exceeded {timeout_s}s")

    verdict = _parse_verdict(result.stdout)
    if verdict is None:
        detail = (result.stderr or result.stdout or "no output")[-200:]
        return CodeVerdict(0, 0, "harness_error", detail)
    return verdict


async def run_public_tests(
    sandbox: SandboxClient,
    task: CodeTask,
    model_code: str | None,
    timeout_s: float = DEFAULT_TEST_TIMEOUT_S,
) -> CodeVerdict:
    """Run only the public subset, for feedback during a rollout.

    Separate entry point from grade_code so the two can never be confused at a
    call site: this one's output is shown to the model, that one's is not.
    """
    public, _ = split_tests(task)
    empty = (not public.test_payload) or (
        isinstance(public.test_payload, list) and not public.test_payload)
    if empty:
        return CodeVerdict(0, 0, "no_public_tests", "")
    return await grade_code(sandbox, public, model_code, timeout_s)


async def grade_code_batch(
    sandbox: SandboxClient,
    tasks: list[CodeTask],
    model_codes: list[str | None],
    timeout_s: float = DEFAULT_TEST_TIMEOUT_S,
) -> list[CodeVerdict]:
    import asyncio

    return await asyncio.gather(
        *(
            grade_code(sandbox, task, code, timeout_s)
            for task, code in zip(tasks, model_codes)
        )
    )
