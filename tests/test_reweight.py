"""Tests for pass@k reward reweighting (rltool.train.reweight).

Pure math, no TRL/GPU. The trainer integration (PassAtKGRPOTrainer) applies the
same factor to the advantage; here we pin the factor's values and the two
properties the integration relies on:
  * a group is scaled by a single positive scalar (relative order/signs preserved),
  * the scalar is monotonic in difficulty (harder prompt -> larger scalar).
"""

from __future__ import annotations

import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rltool.train.reweight import (  # noqa: E402
    grouped_pass_at_k_factor,
    harmonic_number,
    pass_at_k_factor,
    pass_at_k_reweight,
)


def test_harmonic_number():
    assert harmonic_number(1) == 1.0
    assert math.isclose(harmonic_number(4), 1 + 0.5 + 1 / 3 + 0.25, rel_tol=1e-12)
    assert math.isclose(harmonic_number(4), 2.0833333, rel_tol=1e-6)


def test_factor_reference_values_k4():
    # The values quoted in the reference: hard -> ~1.92, mid -> 0.90, easy -> 0.48.
    p = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0])
    c = pass_at_k_factor(p, max_k=4)
    expected = torch.tensor([1.92, 1.3125, 0.90, 0.6375, 0.48])
    assert torch.allclose(c, expected, atol=1e-4)


def test_factor_p1_is_reciprocal_harmonic():
    # p=1 -> q=0 -> only the j=1 term (q**0 == 1) survives -> c = 1 / H_K.
    for k in (1, 2, 4, 8):
        c = pass_at_k_factor(torch.tensor(1.0), max_k=k).item()
        assert math.isclose(c, 1.0 / harmonic_number(k), rel_tol=1e-6)


def test_factor_monotonic_decreasing_in_p():
    p = torch.linspace(0, 1, 21)
    c = pass_at_k_factor(p, max_k=4)
    assert torch.all(c[1:] <= c[:-1] + 1e-6)   # non-increasing in success rate
    assert torch.all(c > 0)                     # always positive: never flips a sign


def test_factor_clamps_out_of_range_p():
    # Defensive: p outside [0,1] is clamped, so no negative q powers / blow-ups.
    assert torch.isclose(pass_at_k_factor(torch.tensor(-0.5)), pass_at_k_factor(torch.tensor(0.0)))
    assert torch.isclose(pass_at_k_factor(torch.tensor(1.5)), pass_at_k_factor(torch.tensor(1.0)))


def test_reweight_scales_hard_group_up_easy_group_down():
    # group 0 is hard (pass@1 = 0.25), group 1 is easy (pass@1 = 0.75).
    rewards = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0])
    groups = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    out = pass_at_k_reweight(rewards, groups, max_k=4)
    # hard group's 1.0 was up-weighted past 1, easy group's 1.0s were pulled below 1
    assert out[0].item() > 1.0
    assert out[4].item() < 1.0
    assert out[0].item() > out[4].item()       # harder prompt weighs more


def test_reweight_is_a_single_scalar_per_group():
    # The property the advantage math depends on: every member of a group is
    # multiplied by the SAME positive c, so within-group order/signs are untouched.
    rewards = torch.tensor([1.0, 0.0, 1.0, 0.0])
    groups = torch.tensor([0, 0, 0, 0])
    out = pass_at_k_reweight(rewards, groups, max_k=4)
    c = pass_at_k_factor(torch.tensor(0.5), max_k=4)
    assert torch.allclose(out, rewards * c)


def test_grouped_factor_matches_contiguous_layout():
    # combined rewards laid out as [g0 x G, g1 x G]; G=2.
    combined = torch.tensor([1.0, 0.0, 1.0, 1.0])   # p = [0.5, 1.0]
    factor = grouped_pass_at_k_factor(combined, num_generations=2, max_k=4)
    assert factor is not None
    expected = torch.tensor([
        pass_at_k_factor(torch.tensor(0.5)).item(),
        pass_at_k_factor(torch.tensor(0.5)).item(),
        pass_at_k_factor(torch.tensor(1.0)).item(),
        pass_at_k_factor(torch.tensor(1.0)).item(),
    ])
    assert torch.allclose(factor, expected, atol=1e-6)


def test_grouped_factor_nan_group_is_no_op():
    # An entirely-unscorable group (all NaN) must get factor 1.0, not NaN.
    combined = torch.tensor([float("nan"), float("nan"), 1.0, 0.0])
    factor = grouped_pass_at_k_factor(combined, num_generations=2, max_k=4)
    assert factor is not None
    assert torch.allclose(factor[:2], torch.ones(2))
    assert not torch.isnan(factor).any()


def test_grouped_factor_partial_nan_uses_scorable_mean():
    # One unscorable rollout in a group: pass@1 is the mean over the scorable ones.
    combined = torch.tensor([1.0, float("nan")])   # scorable mean = 1.0 -> p=1
    factor = grouped_pass_at_k_factor(combined, num_generations=2, max_k=4)
    assert torch.allclose(factor, pass_at_k_factor(torch.tensor(1.0)).expand(2), atol=1e-6)


def test_grouped_factor_returns_none_on_bad_shape():
    # Not divisible by the group size -> None, so the caller skips rather than mis-group.
    assert grouped_pass_at_k_factor(torch.tensor([1.0, 0.0, 1.0]), num_generations=2) is None


def test_advantage_equivalence_reward_vs_advantage_scaling():
    # The crux of the design. PassAtKGRPOTrainer scales the ADVANTAGE by
    # grouped_pass_at_k_factor; that must equal the reference (reweight the REWARD,
    # then subtract the group-mean baseline) whenever advantages are NOT
    # std-normalised (TRL scale_rewards="none"). Verified on a 3-group batch:
    # p = 0.25 (mixed), 0.75 (mixed), 0.0 (all-fail).
    G = 4
    rewards = torch.tensor([1., 0., 0., 0.,  1., 1., 1., 0.,  0., 0., 0., 0.])
    group_ids = torch.arange(rewards.numel()) // G

    def mean_baseline_advantage(r):
        return r - r.view(-1, G).mean(1, keepdim=True).expand(-1, G).reshape(-1)

    adv_reference = mean_baseline_advantage(pass_at_k_reweight(rewards, group_ids, max_k=4))
    adv_trainer = mean_baseline_advantage(rewards) * grouped_pass_at_k_factor(rewards, G, max_k=4)
    assert torch.allclose(adv_reference, adv_trainer, atol=1e-6)
