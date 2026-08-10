"""Pass@k reward reweighting for GRPO.

Turns the default pass@1 objective (maximise P(one sample is correct)) into a
pass@k objective (maximise P(at least one of k samples is correct)) with a single
positive per-prompt scalar on that prompt's reward -- and therefore, uniformly, on
its advantage and its whole gradient contribution.

The factor depends only on the prompt group's current pass@1 rate ``p`` (the mean
correctness of its G rollouts):

    c(p) = (sum_{j=1..K} (1 - p)^{j-1}) / H_K,     H_K = sum_{j=1..K} 1/j

Harder prompt (low p) -> larger c (up-weighted); easy prompt (high p) -> smaller c
(down-weighted). c is monotonic in difficulty and always positive, so it never
flips an advantage's sign -- it only reallocates gradient budget toward prompts the
model currently struggles with. At K=4: c(0)=1.92, c(0.5)=0.90, c(1)=0.48.

WHY IT ONLY WORKS WITHOUT PER-GROUP STD NORMALISATION
Because c is one scalar applied to a whole group, it passes straight through the
group-mean baseline:

    A_i = c*R_i - mean_j(c*R_j) = c*(R_i - mean_j R_j) = c * A_i^orig

but it CANCELS against per-group std normalisation:

    (c*R_i - c*mean) / (c*std) = (R_i - mean) / std = A_i^orig      (a silent no-op)

So it has an effect only when advantages are not std-normalised, i.e. TRL
``scale_rewards="none"`` (the DAPO / Dr.GRPO regime). PassAtKGRPOTrainer enforces
that; this module is pure and just supplies the math.
"""

from __future__ import annotations

import torch


def harmonic_number(max_k: int) -> float:
    """H_K = sum_{j=1..K} 1/j."""
    if max_k < 1:
        raise ValueError(f"max_k must be >= 1, got {max_k}")
    return sum(1.0 / j for j in range(1, max_k + 1))


def pass_at_k_factor(pass1: torch.Tensor, max_k: int = 4) -> torch.Tensor:
    """Elementwise reweight factor c(p) for a tensor of pass@1 rates ``pass1``.

    q**0 == 1 for every element (including q == 0), so c(1) = 1 / H_K.
    """
    p = pass1.clamp(0.0, 1.0)
    q = 1.0 - p
    numerator = sum(q ** (j - 1) for j in range(1, max_k + 1))
    return numerator / harmonic_number(max_k)


def pass_at_k_reweight(
    rewards: torch.Tensor, group_ids: torch.Tensor, max_k: int = 4
) -> torch.Tensor:
    """Reference-faithful reweight: ``reward_i *= c(p_g)`` where ``p_g`` is the mean
    reward of i's group. Returns a new tensor; the input is left unchanged.
    """
    out = rewards.clone().float()
    for g in torch.unique(group_ids):
        m = group_ids == g
        p = out[m].mean().clamp(0.0, 1.0)  # pass@1 for this prompt
        out[m] = out[m] * pass_at_k_factor(p, max_k)
    return out


def grouped_pass_at_k_factor(
    combined_rewards: torch.Tensor, num_generations: int, max_k: int = 4
) -> torch.Tensor | None:
    """Per-sample factor for GRPO groups of ``num_generations`` *contiguous* rollouts.

    ``p`` is the NaN-aware group mean (pass@1); a group that is entirely NaN
    (all rollouts unscorable) gets factor 1.0, i.e. no reweight. Returns a tensor
    shaped like ``combined_rewards``, or ``None`` if the length is not divisible by
    ``num_generations`` (e.g. an eval batch with a different generation count) so
    the caller can skip reweighting rather than mis-group.
    """
    n = combined_rewards.shape[0]
    if num_generations <= 0 or n % num_generations != 0:
        return None
    grouped = combined_rewards.view(-1, num_generations)
    p = torch.nanmean(grouped, dim=1)               # (num_groups,) pass@1 per prompt
    c = pass_at_k_factor(p, max_k)                    # (num_groups,)
    c = torch.nan_to_num(c, nan=1.0)                 # all-NaN group -> no reweight
    return c.repeat_interleave(num_generations)       # (n,)
