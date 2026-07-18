"""Statistics for before/after comparison.

Motivation (PLAN.md section 11): HumanEval has n=164, so the standard error of a
proportion near 45% is ~3.9pp and a naive 95% CI spans about +/-7.6pp. A "+3
point improvement" there is five problems. Reporting bare accuracy deltas at these
sample sizes would let noise masquerade as learning.

Two things fix most of that:

  * Paired tests. Base and trained see identical problems, so the informative
    quantity is the discordant pairs (b, c), not two independent proportions.
    McNemar's exact test is materially more powerful here.
  * Paired bootstrap. Gives a CI on the delta itself, which is what the claim is
    about, rather than on each arm separately.

Implemented with the standard library only -- scipy is not a dependency of this
project and the exact binomial is a few lines.
"""

from __future__ import annotations

import dataclasses
import math
import random


@dataclasses.dataclass
class ProportionCI:
    estimate: float
    low: float
    high: float

    def __str__(self) -> str:
        return f"{self.estimate:.1%} [{self.low:.1%}, {self.high:.1%}]"


@dataclasses.dataclass
class PairedComparison:
    n: int
    base_correct: int
    treat_correct: int
    both_correct: int
    base_only: int  # b: base right, treated wrong (regressions)
    treat_only: int  # c: base wrong, treated right (fixes)
    neither: int
    delta: float
    delta_ci: tuple[float, float]
    p_value: float

    @property
    def significant(self) -> bool:
        return self.p_value < 0.05

    def summary(self) -> str:
        base = self.base_correct / max(self.n, 1)
        treat = self.treat_correct / max(self.n, 1)
        mark = "significant" if self.significant else "NOT significant"
        return (
            f"n={self.n}  base={base:.1%}  trained={treat:.1%}  "
            f"delta={self.delta:+.1%} "
            f"[{self.delta_ci[0]:+.1%}, {self.delta_ci[1]:+.1%}]  "
            f"fixed={self.treat_only} broke={self.base_only}  "
            f"p={self.p_value:.4f} ({mark})"
        )


def wilson_ci(successes: int, n: int, z: float = 1.96) -> ProportionCI:
    """Wilson score interval: behaves near 0 and 1 where the normal one does not."""
    if n == 0:
        return ProportionCI(0.0, 0.0, 0.0)
    p = successes / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return ProportionCI(p, max(0.0, center - margin), min(1.0, center + margin))


def mcnemar_exact(base_only: int, treat_only: int) -> float:
    """Two-sided exact McNemar p-value.

    Under H0 each discordant pair is a fair coin, so the count of one direction is
    Binomial(b + c, 0.5). Exact rather than the chi-square approximation because
    discordant counts here are often small.
    """
    n = base_only + treat_only
    if n == 0:
        return 1.0
    k = min(base_only, treat_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2 * tail)


def paired_bootstrap_ci(
    base: list[bool],
    treated: list[bool],
    iterations: int = 10000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile CI on the accuracy difference, resampling *tasks* (not arms)."""
    if not base:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(base)
    diffs = []
    indices = range(n)
    for _ in range(iterations):
        sample = [rng.choice(indices) for _ in range(n)]
        diffs.append(
            sum(treated[i] for i in sample) / n - sum(base[i] for i in sample) / n
        )
    diffs.sort()
    low = diffs[int((alpha / 2) * iterations)]
    high = diffs[min(int((1 - alpha / 2) * iterations), iterations - 1)]
    return (low, high)


def compare_paired(
    base: list[bool],
    treated: list[bool],
    seed: int = 0,
    bootstrap_iterations: int = 10000,
) -> PairedComparison:
    if len(base) != len(treated):
        raise ValueError(f"unpaired inputs: {len(base)} vs {len(treated)}")

    both = sum(1 for a, b in zip(base, treated) if a and b)
    base_only = sum(1 for a, b in zip(base, treated) if a and not b)
    treat_only = sum(1 for a, b in zip(base, treated) if b and not a)
    neither = sum(1 for a, b in zip(base, treated) if not a and not b)
    n = len(base)

    return PairedComparison(
        n=n,
        base_correct=sum(base),
        treat_correct=sum(treated),
        both_correct=both,
        base_only=base_only,
        treat_only=treat_only,
        neither=neither,
        delta=(sum(treated) - sum(base)) / max(n, 1),
        delta_ci=paired_bootstrap_ci(base, treated, bootstrap_iterations, seed),
        p_value=mcnemar_exact(base_only, treat_only),
    )


def minimum_detectable_effect(n: int, baseline: float = 0.45, z: float = 1.96) -> float:
    """Roughly the smallest delta a single unpaired run could resolve at this n.

    Used to state up front which benchmarks can support a claim and which cannot,
    rather than discovering it after the run.
    """
    se = math.sqrt(baseline * (1 - baseline) / max(n, 1))
    return z * se * math.sqrt(2)
