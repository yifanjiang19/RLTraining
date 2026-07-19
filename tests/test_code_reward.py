"""Public/held-out test splitting for the repair loop.

Separate from test_rewards.py, which covers grading; this file covers only which
tests are shown to the model and which decide the reward.
"""

from __future__ import annotations

import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rltool.rewards.code_reward import (  # noqa: E402
    CodeTask,
    set_split_salt,
    split_tests,
)




class TestPublicSplitIsPseudoRandomPerTask:
    """Which test is public varies across problems but is fixed per problem.

    Always taking test #1 made the public subset least informative by
    construction -- MBPP's first assert is typically the simplest input. Measured:
    233 rollouts passed the public test and 31 of those still failed the graded
    set.

    It must NOT vary per call. GRPO's advantage is the spread within a group of G
    rollouts on one prompt; a different public test per rollout means a different
    held-out remainder, so a rollout could score 0 for drawing a harder remainder
    rather than for being worse -- variance landing straight in the baseline.
    """

    def _task(self, task_id="mbpp-11", n=3):
        return CodeTask(task_id, "p", "asserts",
                        [f"assert f({i})" for i in range(n)])

    def test_stable_across_calls_for_the_same_task(self):
        task = self._task()
        first = split_tests(task)[0].test_payload
        for _ in range(5):
            assert split_tests(task)[0].test_payload == first

    def test_stable_across_processes(self):
        """Keyed with hashlib, not hash(): PYTHONHASHSEED randomises str hashing
        per process, which would desync a training run from a later re-grade."""
        code = (
            "import sys; sys.path.insert(0,'src');"
            "from rltool.rewards.code_reward import CodeTask, split_tests;"
            "t=CodeTask('mbpp-11','p','asserts',['assert f(0)','assert f(1)','assert f(2)']);"
            "print(split_tests(t)[0].test_payload[0])"
        )
        out = {subprocess.run([sys.executable, "-c", code], capture_output=True,
                              text=True, env={"PYTHONHASHSEED": s, "PATH": "/usr/bin:/bin"},
                              cwd=os.path.join(os.path.dirname(__file__), "..")).stdout.strip()
               for s in ("0", "1", "12345")}
        assert len(out) == 1, f"split differs by PYTHONHASHSEED: {out}"

    def test_not_always_the_first_test(self):
        chosen = {split_tests(self._task(f"mbpp-{i}"))[0].test_payload[0]
                  for i in range(50)}
        assert len(chosen) > 1, "public test is still always the same index"

    def test_split_is_disjoint_and_complete(self):
        for n_public in (1, 2):
            task = self._task(n=4)
            public, heldout = split_tests(task, n_public=n_public)
            assert len(public.test_payload) == n_public
            assert sorted(public.test_payload + heldout.test_payload) == sorted(
                task.test_payload)
            assert not set(public.test_payload) & set(heldout.test_payload)

    def test_seed_shifts_the_assignment(self):
        differ = sum(
            split_tests(self._task(f"mbpp-{i}"), seed=0)[0].test_payload
            != split_tests(self._task(f"mbpp-{i}"), seed=1)[0].test_payload
            for i in range(100)
        )
        assert differ > 20, "seed does not change which test is public"


class TestSplitVariesAcrossSteps:
    """Training re-rolls the split each step; eval stays deterministic.

    The load-bearing property is not the randomness -- it is that BOTH call sites
    read the same value within a step:

        tools/loop.py  -> run_public_tests  decides what the model is SHOWN
        train/grpo.py  -> split_tests       decides what it is GRADED on

    A disagreement means the model is shown an assert and graded on a set that
    still contains it, which is the leak the split exists to prevent and would be
    invisible in every metric.
    """

    def _task(self):
        return CodeTask("mbpp-11", "p", "asserts", ["A", "B", "C"])

    def teardown_method(self):
        set_split_salt(0)

    def test_split_changes_across_steps(self):
        seen = set()
        for step in range(30):
            set_split_salt(step)
            seen.add(split_tests(self._task())[0].test_payload[0])
        assert len(seen) > 1, "split is identical on every step"

    def test_split_is_constant_within_a_step(self):
        """G rollouts of one prompt must share a split or advantages are noise."""
        set_split_salt(7)
        first = split_tests(self._task())[0].test_payload
        for _ in range(16):
            assert split_tests(self._task())[0].test_payload == first

    def test_shown_and_graded_never_overlap_at_any_step(self):
        """The property that actually matters, checked at every step."""
        for step in range(50):
            set_split_salt(step)
            public, heldout = split_tests(self._task())
            assert not set(public.test_payload) & set(heldout.test_payload)
            assert sorted(public.test_payload + heldout.test_payload) == ["A", "B", "C"]

    def test_eval_is_deterministic_at_the_default_salt(self):
        """Eval never sets the salt, so results stay reproducible run to run."""
        set_split_salt(0)
        baseline = split_tests(self._task())[0].test_payload
        set_split_salt(0)
        assert split_tests(self._task())[0].test_payload == baseline

    def test_uniform_over_steps(self):
        import collections

        counts = collections.Counter()
        for step in range(300):
            set_split_salt(step)
            counts[split_tests(self._task())[0].test_payload[0]] += 1
        assert min(counts.values()) > 60, f"skewed across steps: {dict(counts)}"


class TestTrainingAndEvalGradeTheSameSet:
    """The training reward and the benchmark number must mean the same thing.

    Training used to grade the held-out remainder while eval graded everything, so
    "correct" differed between the number being optimised and the number reported.
    Two changes retired the reason for that split:

      * the public test is sampled per step, so there is no fixed target to
        special-case -- next step a different test is public;
      * grading is all-or-nothing, so passing the shown test alone scores zero.
    """

    def test_neither_grpo_nor_harness_narrows_the_graded_set(self):
        import inspect

        from rltool.eval import harness as harness_mod
        from rltool.train import grpo as grpo_mod

        for mod, name in ((grpo_mod, "train/grpo.py"),
                          (harness_mod, "eval/harness.py")):
            src = inspect.getsource(mod)
            body = "\n".join(
                l for l in src.splitlines() if not l.strip().startswith("#")
            )
            assert "split_tests(" not in body, (
                f"{name} narrows the graded set; training and eval must grade "
                "the full task so the reward and the reported metric agree"
            )

    def test_public_test_is_still_shown_despite_full_grading(self):
        """run_public_tests must keep splitting -- only the REWARD basis changed."""
        import inspect

        from rltool.rewards import code_reward

        src = inspect.getsource(code_reward.run_public_tests)
        assert "split_tests(" in src
