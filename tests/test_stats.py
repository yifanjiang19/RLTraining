"""Tests for the paired statistics used in the before/after comparison."""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rltool.eval.stats import (  # noqa: E402
    compare_paired,
    mcnemar_exact,
    minimum_detectable_effect,
    wilson_ci,
)


class TestWilsonCI:
    def test_midrange(self):
        ci = wilson_ci(45, 100)
        assert ci.low < 0.45 < ci.high
        assert 0.30 < ci.low and ci.high < 0.60

    def test_handles_zero_without_degenerating(self):
        ci = wilson_ci(0, 50)
        assert ci.low == 0.0
        assert ci.high > 0.0, "normal approximation would give a zero-width interval"

    def test_handles_perfect_score(self):
        ci = wilson_ci(50, 50)
        assert ci.high == 1.0
        assert ci.low < 1.0

    def test_empty(self):
        assert wilson_ci(0, 0).estimate == 0.0

    def test_narrows_with_n(self):
        small = wilson_ci(45, 100)
        large = wilson_ci(450, 1000)
        assert (large.high - large.low) < (small.high - small.low)


class TestMcNemar:
    def test_no_discordant_pairs(self):
        assert mcnemar_exact(0, 0) == 1.0

    def test_symmetric_is_not_significant(self):
        assert mcnemar_exact(10, 10) > 0.05

    def test_strongly_asymmetric_is_significant(self):
        assert mcnemar_exact(1, 20) < 0.001

    def test_is_symmetric_in_arguments(self):
        assert mcnemar_exact(3, 17) == mcnemar_exact(17, 3)

    def test_small_counts_stay_conservative(self):
        """2 vs 0 is too little evidence, and the exact test should say so."""
        assert mcnemar_exact(0, 2) > 0.05


class TestComparePaired:
    def test_pure_improvement(self):
        base = [False] * 100
        treated = [True] * 20 + [False] * 80
        result = compare_paired(base, treated, bootstrap_iterations=500)
        assert result.treat_only == 20
        assert result.base_only == 0
        assert result.delta == pytest.approx(0.20)
        assert result.significant

    def test_no_change_is_not_significant(self):
        base = [True] * 45 + [False] * 55
        result = compare_paired(base, list(base), bootstrap_iterations=500)
        assert result.delta == 0.0
        assert not result.significant

    def test_offsetting_changes_net_zero(self):
        """Equal fixes and regressions must not read as improvement."""
        base = [True] * 10 + [False] * 10
        treated = [False] * 10 + [True] * 10
        result = compare_paired(base, treated, bootstrap_iterations=500)
        assert result.delta == 0.0
        assert result.base_only == 10 and result.treat_only == 10
        assert not result.significant

    def test_small_sample_improvement_is_not_oversold(self):
        """The HumanEval-scale case: +3 points on n=164 is 5 problems."""
        base = [True] * 74 + [False] * 90
        treated = [True] * 79 + [False] * 85
        result = compare_paired(base, treated, bootstrap_iterations=1000)
        assert result.delta == pytest.approx(5 / 164, abs=1e-6)
        assert not result.significant, "a 5-problem swing should not clear p<0.05"

    def test_bootstrap_ci_brackets_delta(self):
        base = [False] * 100
        treated = [True] * 30 + [False] * 70
        result = compare_paired(base, treated, bootstrap_iterations=2000)
        low, high = result.delta_ci
        assert low <= result.delta <= high

    def test_unpaired_lengths_raise(self):
        with pytest.raises(ValueError, match="unpaired"):
            compare_paired([True], [True, False])

    def test_counts_partition_the_sample(self):
        base = [True, True, False, False, True]
        treated = [True, False, True, False, False]
        result = compare_paired(base, treated, bootstrap_iterations=200)
        assert (
            result.both_correct + result.base_only + result.treat_only + result.neither
            == result.n
        )


class TestMinimumDetectableEffect:
    def test_humaneval_needs_a_large_delta(self):
        mde = minimum_detectable_effect(164)
        assert mde > 0.10, "n=164 cannot resolve small deltas unpaired"

    def test_gsm8k_full_beats_subsample(self):
        assert minimum_detectable_effect(1319) < minimum_detectable_effect(500)
