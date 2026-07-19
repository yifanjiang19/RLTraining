"""Grading must never score a test the model was shown.

Assert #1 reaches the model two ways: the EvalPlus-style prompt puts it in the
question, and a repair turn shows it as <test_result>. Eval previously graded on
the full task in both cases, disagreeing with the training reward, which uses the
held-out split.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rltool.data.schema import Example  # noqa: E402
from rltool.rewards.code_reward import split_tests  # noqa: E402


def _example() -> Example:
    return Example(
        task_id="mbpp-1",
        task_type="code",
        source="mbpp",
        question="Add two numbers.",
        test_kind="asserts",
        test_payload=["assert add(1,2) == 3", "assert add(0,0) == 0",
                      "assert add(-1,1) == 0"],
        signature="def add(a, b):",
    )


class TestPromptLeak:
    def test_default_prompt_hides_every_test(self):
        prompt = _example().prompt()
        assert "assert" not in prompt

    def test_evalplus_prompt_shows_exactly_the_first_test(self):
        prompt = _example().prompt(show_first_test=True)
        assert "assert add(1,2) == 3" in prompt
        # the other two must stay hidden -- they are what the grade rests on
        assert "add(0,0)" not in prompt
        assert "add(-1,1)" not in prompt


class TestHeldOutSplit:
    def test_split_removes_the_shown_assert_from_grading(self):
        """Whichever assert is public must not also be held out.

        Asserts the property, not a fixed index: which test is public is chosen
        pseudo-randomly from the task_id (see code_reward.split_tests), so
        pinning it to the first would test the old behaviour.
        """
        task = _example().to_code_task()
        public, heldout = split_tests(task, n_public=1)

        assert len(public.test_payload) == 1
        shown = public.test_payload[0]
        assert shown not in heldout.test_payload, "the shown assert is also graded"
        assert sorted(public.test_payload + heldout.test_payload) == sorted(
            task.test_payload), "split lost or duplicated a test"

    def test_eval_grades_on_every_test_even_when_one_was_shown(self):
        """Eval grades the FULL set; held-out belongs to training only.

        The distinction is what the number is for. Training reward is an
        optimization target -- showing a test lets the policy special-case it, so
        train/grpo.py grades held-out. Eval measures a frozen model against the
        benchmark, so it must use every test the benchmark defines, or the number
        compares to nothing: not to published MBPP figures, and not to this
        project's own repair=0 arms.
        """
        import inspect

        from rltool.eval import harness as harness_mod

        src = inspect.getsource(harness_mod.EvalHarness.grade)
        assert "to_code_task()" in src
        assert "split_tests" not in src, (
            "eval must not narrow the graded set; held-out grading is a training "
            "concern and splitting here would break the repair A/B"
        )
