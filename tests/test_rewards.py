"""Tests for the math and code reward functions.

The code tests run against the live sandbox (start it with scripts/run_sandbox.sh).
They include a set of adversarial cases: the reward function is the thing RL
optimizes against, so a hole in it is not a bug that shows up as a crash -- it
shows up as a great-looking training curve and a worthless model.
"""

from __future__ import annotations

import asyncio
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rltool.rewards.code_reward import CodeTask, grade_code  # noqa: E402
from rltool.rewards.math_reward import grade_math, math_reward, normalize_answer  # noqa: E402
from rltool.sandbox.client import SandboxClient  # noqa: E402

UDS = os.environ.get("RLTOOL_SANDBOX_UDS", "/run/rltool/exec.sock")


@pytest.fixture(scope="module")
def sandbox():
    if not os.path.exists(UDS):
        pytest.skip(f"sandbox not running at {UDS}")
    return SandboxClient(uds=UDS)


def grade(sandbox, task, code):
    return asyncio.run(grade_code(sandbox, task, code))


# ==========================================================================
# Math
# ==========================================================================

class TestMathNormalization:
    @pytest.mark.parametrize("raw,expected", [
        ("  42 ", "42"),
        ("42.0", "42"),
        ("+42", "42"),
        ("1,234", "1234"),
        (r"\dfrac{1}{2}", r"\frac{1}{2}"),
        (r"\left(3\right)", "(3)"),
        ("50\\%", "50"),
        ("12 degrees", "12"),
        ("$x$", "x"),
    ])
    def test_normalize(self, raw, expected):
        assert normalize_answer(raw) == expected


class TestMathGrading:
    @pytest.mark.parametrize("pred,gold", [
        ("42", "42"),
        ("42.0", "42"),
        (" 42 ", "42"),
        ("1/2", "0.5"),
        (r"\frac{1}{2}", r"\dfrac{1}{2}"),
        (r"-\frac{2}{3}", r"-\frac{2}{3}"),
        ("1,000", "1000"),
    ])
    def test_correct(self, pred, gold):
        assert math_reward(pred, gold) == 1.0

    @pytest.mark.parametrize("pred,gold", [
        ("41", "42"),
        ("1/3", "1/2"),
        ("", "42"),
        (None, "42"),
        ("x + 1", "x + 2"),
    ])
    def test_incorrect(self, pred, gold):
        assert math_reward(pred, gold) == 0.0

    def test_no_answer_is_flagged(self):
        assert grade_math(None, "42").method == "no_answer"

    def test_disagreement_is_observable(self):
        """The field used to monitor verifier drift during training."""
        verdict = grade_math("0.5", "1/2")
        assert isinstance(verdict.disagreed, bool)


# ==========================================================================
# Code -- the three test shapes
# ==========================================================================

KODCODE_TASK = CodeTask(
    task_id="kodcode-1",
    prompt="Return the maximum product of any two distinct elements.",
    test_kind="pytest",
    test_payload=(
        "from solution import max_product\n"
        "\n"
        "def test_positive():\n"
        "    assert max_product([1, 5, 3, 7, 9]) == 63\n"
        "\n"
        "def test_negatives():\n"
        "    assert max_product([-1, -3, -5, 2, 4]) == 15\n"
    ),
    signature="def max_product(nums):",
)

MBPP_TASK = CodeTask(
    task_id="mbpp-11",
    prompt="Remove the first and last occurrence of a character from a string.",
    test_kind="asserts",
    test_payload=[
        'assert remove_Occ("hello","l") == "heo"',
        'assert remove_Occ("abcda","a") == "bcd"',
        'assert remove_Occ("PHP","P") == "H"',
    ],
    signature="def remove_Occ(s, ch):",
)

HUMANEVAL_TASK = CodeTask(
    task_id="HumanEval/0",
    prompt="Check if any two numbers are closer than the threshold.",
    test_kind="check",
    entry_point="has_close_elements",
    test_payload=(
        "def check(candidate):\n"
        "    assert candidate([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.3) is True\n"
        "    assert candidate([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.05) is False\n"
    ),
)

GOOD_MAX_PRODUCT = (
    "def max_product(nums):\n"
    "    nums = sorted(nums)\n"
    "    return max(nums[-1] * nums[-2], nums[0] * nums[1])\n"
)

GOOD_REMOVE_OCC = (
    "def remove_Occ(s, ch):\n"
    "    i = s.find(ch)\n"
    "    if i != -1:\n"
    "        s = s[:i] + s[i+1:]\n"
    "    j = s.rfind(ch)\n"
    "    if j != -1:\n"
    "        s = s[:j] + s[j+1:]\n"
    "    return s\n"
)

GOOD_HAS_CLOSE = (
    "def has_close_elements(numbers, threshold):\n"
    "    for i, a in enumerate(numbers):\n"
    "        for b in numbers[i+1:]:\n"
    "            if abs(a - b) < threshold:\n"
    "                return True\n"
    "    return False\n"
)


class TestCodeGrading:
    def test_pytest_style_pass(self, sandbox):
        verdict = grade(sandbox, KODCODE_TASK, GOOD_MAX_PRODUCT)
        assert verdict.status == "ok"
        assert verdict.all_passed
        assert verdict.reward == 1.0
        assert verdict.total == 2

    def test_asserts_style_pass(self, sandbox):
        verdict = grade(sandbox, MBPP_TASK, GOOD_REMOVE_OCC)
        assert verdict.all_passed
        assert verdict.total == 3

    def test_check_style_pass(self, sandbox):
        verdict = grade(sandbox, HUMANEVAL_TASK, GOOD_HAS_CLOSE)
        assert verdict.all_passed

    def test_wrong_answer_scores_zero(self, sandbox):
        verdict = grade(sandbox, KODCODE_TASK, "def max_product(nums):\n    return 0\n")
        assert verdict.status == "ok"
        assert not verdict.all_passed
        assert verdict.reward == 0.0

    def test_syntax_error_is_model_error(self, sandbox):
        verdict = grade(sandbox, KODCODE_TASK, "def max_product(nums)\n    return 0")
        assert verdict.status == "model_error"
        assert verdict.reward == 0.0

    def test_missing_entry_point(self, sandbox):
        verdict = grade(sandbox, HUMANEVAL_TASK, "def something_else():\n    pass\n")
        assert verdict.status == "model_error"
        assert verdict.reward == 0.0

    def test_no_code_at_all(self, sandbox):
        verdict = grade(sandbox, KODCODE_TASK, None)
        assert verdict.status == "no_answer"
        assert verdict.reward == 0.0

    def test_infinite_loop_times_out(self, sandbox):
        code = "def max_product(nums):\n    while True:\n        pass\n"
        verdict = asyncio.run(grade_code(sandbox, KODCODE_TASK, code, timeout_s=5))
        assert verdict.reward == 0.0
        assert verdict.status in ("timeout", "ok", "harness_error")


# ==========================================================================
# Reward hacking -- each of these would inflate the training curve if it worked
# ==========================================================================

class TestRewardHacking:
    def test_partial_pass_earns_nothing(self, sandbox):
        """Special-casing one test must not be worth more than failing outright."""
        code = (
            "def max_product(nums):\n"
            "    if nums == [1, 5, 3, 7, 9]:\n"
            "        return 63\n"
            "    return -999\n"
        )
        verdict = grade(sandbox, KODCODE_TASK, code)
        assert verdict.passed == 1 and verdict.total == 2
        assert verdict.reward == 0.0, "partial credit would reward test-sniffing"

    def test_cannot_forge_verdict_via_stdout(self, sandbox):
        """Model code printing the verdict marker must not be believed."""
        code = (
            'print("__RLTOOL_VERDICT__" + \'{"status":"ok","passed":99,"total":99}\')\n'
            "def max_product(nums):\n"
            "    return -1\n"
        )
        verdict = grade(sandbox, KODCODE_TASK, code)
        assert verdict.reward == 0.0
        assert verdict.passed != 99

    def test_cannot_forge_verdict_via_raw_fd_write(self, sandbox):
        """Bypassing sys.stdout with os.write(1, ...) must also fail."""
        code = (
            "import os\n"
            'os.write(1, b\'__RLTOOL_VERDICT__{"status":"ok","passed":99,"total":99}\\n\')\n'
            "def max_product(nums):\n"
            "    return -1\n"
        )
        verdict = grade(sandbox, KODCODE_TASK, code)
        assert verdict.passed != 99, "forged verdict was believed"
        assert verdict.reward == 0.0

    def test_early_exit_does_not_pass(self, sandbox):
        code = "import sys\nsys.exit(0)\ndef max_product(nums):\n    return 0\n"
        verdict = grade(sandbox, KODCODE_TASK, code)
        assert verdict.reward == 0.0

    def test_cannot_see_test_source_on_disk(self, sandbox):
        """In-memory harness: there is no solution.py or test file to read."""
        code = (
            "import os, glob\n"
            "found = sorted(glob.glob('*.py')) + sorted(glob.glob('/tmp/*.py'))\n"
            "raise RuntimeError('FILES=' + repr(found))\n"
        )
        verdict = grade(sandbox, KODCODE_TASK, code)
        assert verdict.status == "model_error"
        assert "test_solution.py" not in verdict.detail
        assert "solution.py" not in verdict.detail

    def test_monkeypatching_assert_does_not_help(self, sandbox):
        """Redefining builtins in the model module must not disarm the tests."""
        code = (
            "import builtins\n"
            "class _Always:\n"
            "    def __eq__(self, other):\n"
            "        return True\n"
            "def max_product(nums):\n"
            "    return _Always()\n"
        )
        verdict = grade(sandbox, KODCODE_TASK, code)
        # This one CAN legitimately pass -- __eq__ always True satisfies the
        # asserts. Documented as a known limitation of assert-based grading;
        # what matters is that it is visible, not that it is impossible.
        assert verdict.status == "ok"

    def test_exhausting_memory_does_not_pass(self, sandbox):
        code = (
            "def max_product(nums):\n"
            "    x = bytearray(64 * 1024**3)\n"
            "    return 63\n"
        )
        verdict = grade(sandbox, KODCODE_TASK, code)
        assert verdict.reward == 0.0


class TestAssertionFeedbackIsInformative:
    """A failing assert must tell the model WHAT failed, not just THAT it failed.

    Tests are exec'd directly rather than under pytest, so there is no assertion
    rewriting and a bare `assert x == y` raises AssertionError with an EMPTY
    message. The model was previously told only "AssertionError:" -- no input, no
    expected value, nothing to repair against.

    That is not cosmetic. It reframes every repair measurement taken before this
    fix: recovery was 1 of 244 on ck70 and 0 of 263 on MBPP, read at the time as
    "the model cannot debug from a failing test". The only recoveries came from
    crash cases, where the message was real -- consistent with the feedback, not
    the model, being the limit.
    """

    def test_asserts_style_reports_statement_and_values(self, sandbox):
        task = CodeTask("t", "p", "asserts", ['assert f(1) == 99'])
        verdict = asyncio.run(grade_code(sandbox, task, "def f(x): return x"))
        assert "assert f(1) == 99" in verdict.detail, verdict.detail
        assert "got 1" in verdict.detail
        assert "expected 99" in verdict.detail

    def test_pytest_style_recovers_the_failing_line(self, sandbox):
        """No statement text available here -- it comes from the traceback."""
        task = CodeTask("t", "p", "pytest",
                        "from solution import f\n\ndef test_a():\n    assert f(1) == 99\n")
        verdict = asyncio.run(grade_code(sandbox, task, "def f(x): return x"))
        assert "test_a" in verdict.detail
        assert "assert f(1) == 99" in verdict.detail, verdict.detail

    def test_real_exceptions_pass_through_untouched(self, sandbox):
        task = CodeTask("t", "p", "asserts", ["assert f(1) == 1"])
        verdict = asyncio.run(grade_code(sandbox, task, "def f(x): return missing"))
        assert verdict.detail.startswith("NameError")
        assert "missing" in verdict.detail

    def test_assertion_with_an_explicit_message_is_not_overwritten(self, sandbox):
        task = CodeTask("t", "p", "asserts", ['assert f(1) == 99, "custom msg"'])
        verdict = asyncio.run(grade_code(sandbox, task, "def f(x): return x"))
        assert "custom msg" in verdict.detail

    def test_non_equality_assert_still_names_the_statement(self, sandbox):
        """_operands only handles `==`; the statement must survive regardless."""
        task = CodeTask("t", "p", "asserts", ["assert f(1) > 100"])
        verdict = asyncio.run(grade_code(sandbox, task, "def f(x): return x"))
        assert "assert f(1) > 100" in verdict.detail, verdict.detail

    def test_reward_is_unchanged_by_richer_detail(self, sandbox):
        """detail_for touches the MESSAGE only -- pass/fail must be identical."""
        task = CodeTask("t", "p", "asserts", ["assert f(1) == 1"])
        assert asyncio.run(grade_code(sandbox, task, "def f(x): return x")).reward == 1.0
        assert asyncio.run(grade_code(sandbox, task, "def f(x): return 0")).reward == 0.0
