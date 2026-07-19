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

# Per-step salt for the public/held-out split. Training re-rolls this each step so
# a problem does not present the same public test for the whole run; eval never
# touches it, so evaluation stays deterministic and reproducible.
#
# It is module-level state, which is ugly, but the alternative is worse. The split
# is computed at TWO call sites that must agree within a step:
#
#   tools/loop.py     -> run_public_tests   decides what the model is SHOWN
#   train/grpo.py     -> split_tests        decides what the model is GRADED on
#
# If those disagree by even one test, the model is shown assert A and then graded
# on a remainder that still contains A -- the exact leak the split exists to
# prevent, and it would be invisible in every metric. Threading a step number
# through the engine, the protocol and the reward closure would give four more
# places for them to drift apart. One value, set once per step, cannot.
_SPLIT_SALT = 0


def set_split_salt(value: int) -> None:
    """Set the per-step split salt. Called once per step by the rollout func."""
    global _SPLIT_SALT
    _SPLIT_SALT = int(value)


def get_split_salt() -> int:
    return _SPLIT_SALT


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


def split_tests(task: "CodeTask", n_public: int = 1,
                seed: int | None = None) -> tuple["CodeTask", "CodeTask"]:
    """Split a task's tests into a public subset and a held-out remainder.

    The public subset is shown to the model as execution feedback so it can repair
    its solution; the remainder is what the reward is computed on and is never
    shown. Without that separation the loop is self-defeating: assertion messages
    now carry the failing statement and both operand values (see detail_for in
    _HARNESS), so feeding back failures from the grading tests would be showing
    the grading key, and the policy could special-case it rather than write the
    function.

    Note this became true only when detail_for was added. Before that, a bare
    `assert x == y` produced an EMPTY AssertionError -- the split was guarding a
    leak that did not exist, while the model received feedback with nothing in it.

    Which tests are public is chosen pseudo-randomly from the task_id, NOT always
    the first. Test #1 is systematically the easy case -- MBPP's first assert is
    typically the simplest input -- so a fixed first-slice made the public subset
    least informative by construction: 233 rollouts passed the public test and 31
    of those still failed the graded set.

    The choice is keyed on task_id and therefore STABLE for a given problem. It is
    deliberately not random per call. GRPO's advantage is the spread within a group
    of G rollouts on the same prompt; if each rollout drew a different public test
    it would also get a different held-out remainder, so a rollout could score 0
    for having drawn a harder remainder rather than for being worse, and that
    variance would land directly in the baseline the algorithm subtracts. Stable
    per problem, varied across problems, is what removes the easy-case bias without
    buying that.

    `seed` shifts the assignment for every task at once. It defaults to the
    module-level salt, which TRAINING re-rolls every step (see set_split_salt), so
    a problem does not present the same public test for the whole run. Evaluation
    never sets the salt, so it stays at 0 and eval is deterministic.

    Non-stationarity across steps is deliberate and is safe here: GRPO's baseline
    is the mean within a group of G rollouts on one prompt in one step, so there
    is no cross-step baseline for a changing split to corrupt. Within a step the
    salt is constant, which is what keeps those G rewards comparable.

    Returns (public, heldout). If a task has too few tests to split, the public
    half is empty and the whole set stays held out: no feedback, but the reward
    remains sound.
    """
    import copy
    import hashlib
    import re

    public = copy.deepcopy(task)
    heldout = copy.deepcopy(task)

    def _public_indices(n: int) -> set[int]:
        """Which of n tests are public. Keyed on task_id, so stable per problem.

        hashlib rather than hash(): PYTHONHASHSEED randomises str hashing per
        process, which would make the split differ between the training run and
        any later re-grade of the same checkpoint.
        """
        salt = _SPLIT_SALT if seed is None else seed
        digest = hashlib.sha256(f"{task.task_id}:{salt}".encode()).digest()
        order = sorted(range(n), key=lambda i: digest[i % len(digest)] * n + i)
        return set(order[:n_public])

    if task.test_kind == "asserts":
        stmts = task.test_payload if isinstance(task.test_payload, list) else []
        if len(stmts) <= n_public:
            public.test_payload, heldout.test_payload = [], stmts
        else:
            keep = _public_indices(len(stmts))
            public.test_payload = [s for i, s in enumerate(stmts) if i in keep]
            heldout.test_payload = [s for i, s in enumerate(stmts) if i not in keep]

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
            keep = _public_indices(len(fns))
            public.test_payload = header + "".join(
                f for i, f in enumerate(fns) if i in keep)
            heldout.test_payload = header + "".join(
                f for i, f in enumerate(fns) if i not in keep)

    elif task.test_kind == "check":
        # A single check(candidate) body of asserts; split the assert lines.
        text = str(task.test_payload)
        lines = text.splitlines()
        idx = [i for i, l in enumerate(lines) if re.match(r"\s*assert ", l)]
        if len(idx) <= n_public:
            public.test_payload, heldout.test_payload = "", text
        else:
            chosen = _public_indices(len(idx))
            keep = {l for j, l in enumerate(idx) if j in chosen}
            drop = {l for j, l in enumerate(idx) if j not in chosen}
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
import sys, json, types, io, contextlib, traceback, ast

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

def _failing_line(exc, source):
    """Source line where the assert fired, via the deepest traceback frame.

    Tests are exec'd directly rather than run under pytest, so there is no
    assertion rewriting and a bare `assert x == y` raises AssertionError with an
    EMPTY message. Without this the model is told only "AssertionError:" -- no
    input, no expected value, nothing to repair against.
    """
    try:
        tb = exc.__traceback__
        while tb.tb_next is not None:
            tb = tb.tb_next
        lines = source.splitlines()
        n = tb.tb_lineno
        if 0 < n <= len(lines):
            return lines[n - 1].strip()
    except BaseException:
        pass
    return ""

def _operands(stmt, ns):
    """`(got X, expected Y)` for a simple `assert a == b`.

    Re-evaluates both sides in the test namespace. Best effort: anything with a
    side effect, or that raises on the second call, yields no annotation rather
    than a wrong one.
    """
    try:
        node = ast.parse(stmt.strip()).body[0]
        if not isinstance(node, ast.Assert):
            return ""
        test = node.test
        if not isinstance(test, ast.Compare) or len(test.ops) != 1:
            return ""
        if not isinstance(test.ops[0], ast.Eq):
            return ""
        with contextlib.redirect_stdout(_sink), contextlib.redirect_stderr(_sink):
            got = eval(compile(ast.Expression(test.left), "<l>", "eval"), ns)
            want = eval(compile(ast.Expression(test.comparators[0]), "<r>", "eval"), ns)
        return " (got " + repr(got)[:80] + ", expected " + repr(want)[:80] + ")"
    except BaseException:
        return ""

def detail_for(exc, stmt=None, source=None, ns=None):
    """Message the MODEL sees. Falls back to the source line for bare asserts."""
    name = type(exc).__name__
    msg = str(exc)
    if name != "AssertionError" or msg:
        return (name + ": " + msg)[:300]
    line = stmt.strip() if stmt is not None else _failing_line(exc, source or "")
    if not line:
        return "AssertionError: (no detail available)"
    extra = _operands(line, ns) if ns is not None else ""
    return ("AssertionError: " + line + extra)[:300]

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
                failures.append(name + " -> " + detail_for(
                    exc, source=TEST_PAYLOAD, ns=ns))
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
                failures.append(detail_for(exc, stmt=stmt, ns=ns))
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
            _passed, _detail = 0, detail_for(exc, source=TEST_PAYLOAD, ns=ns)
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
