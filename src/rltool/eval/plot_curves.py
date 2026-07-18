"""Plot GRPO training curves from a run log.

    python -m rltool.eval.plot_curves --log results/logs/train_main.log \
        --out results/curves/training.png

Small multiples rather than one crowded axis: the metrics have unrelated scales
(reward in [0,1], length in tokens, grad norm spanning decades), and overlaying
them would require a second y-axis, which makes the relationship between two
series a function of two arbitrary scale choices.

Panels are ordered by what they diagnose, not by prettiness:

  1 reward by domain          did it learn
  2 frac_reward_zero_std      is there anything TO learn from -- the fraction of
                              GRPO groups whose G rollouts all scored alike and
                              therefore contributed zero advantage
  3 completion length         length hacking / collapse
  4 entropy                   policy collapse
  5 grad norm                 optimisation health
  6 importance sampling ratio vLLM-vs-training-backend logprob agreement; a drift
                              away from 1.0 means the two disagree about what the
                              policy did, which invalidates the gradient
"""

from __future__ import annotations

import argparse
import ast
import re
from pathlib import Path

# Slots 1-4 of the reference categorical palette, used in fixed order (never
# cycled). Documented there as passing CVD and normal-vision separation gates.
SERIES = ["#2a78d6", "#008300", "#e87ba4", "#eda100"]
INK = "#1a1a19"
MUTED = "#6b6a63"
GRID = "#e4e3dd"

LOG_DICT = re.compile(r"\{'loss':.*?'epoch': '[^']*'\}")


def parse_log(path: Path) -> list[dict]:
    """Extract TRL's per-step metric dicts. Values are logged as strings."""
    records = []
    for match in LOG_DICT.finditer(path.read_text(errors="replace")):
        try:
            raw = ast.literal_eval(match.group(0))
        except (ValueError, SyntaxError):
            continue
        row = {}
        for key, value in raw.items():
            try:
                row[key] = float(value)
            except (TypeError, ValueError):
                pass
        if row:
            records.append(row)
    return records


def series(records: list[dict], key: str) -> tuple[list[int], list[float]]:
    xs, ys = [], []
    for i, row in enumerate(records, start=1):
        if key in row:
            xs.append(i)
            ys.append(row[key])
    return xs, ys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, default=Path("results/logs/train_latest.log"))
    parser.add_argument("--out", type=Path, default=Path("results/curves/training.png"))
    parser.add_argument("--title", default="GRPO — Qwen2.5-1.5B-Instruct with code tool")
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    records = parse_log(args.log)
    if not records:
        raise SystemExit(f"no metric records found in {args.log}")
    print(f"parsed {len(records)} logged steps")

    plt.rcParams.update({
        "font.size": 9,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    fig.suptitle(args.title, fontsize=12, color=INK, x=0.5, y=0.98)

    def style(ax, title, ylabel=None):
        ax.set_title(title, fontsize=10, color=INK, loc="left", pad=8)
        ax.grid(True, color=GRID, linewidth=0.8, alpha=0.9)
        ax.set_axisbelow(True)
        ax.set_xlabel("step")
        if ylabel:
            ax.set_ylabel(ylabel)

    # 1. reward by domain -- two series, so a legend is required
    ax = axes[0][0]
    for slot, (key, label) in enumerate(
        [("rewards/math/mean", "math"), ("rewards/code/mean", "code")]
    ):
        xs, ys = series(records, key)
        if xs:
            ax.plot(xs, ys, color=SERIES[slot], linewidth=2, label=label)
    style(ax, "Reward by domain", "mean reward")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, loc="upper left", labelcolor=MUTED)

    # 2. the GRPO signal-health metric
    ax = axes[0][1]
    xs, ys = series(records, "frac_reward_zero_std")
    if xs:
        ax.plot(xs, ys, color=SERIES[2], linewidth=2)
    style(ax, "Groups with zero advantage", "fraction")
    ax.set_ylim(0, 1)
    ax.text(0.02, 0.06, "higher = more wasted compute", transform=ax.transAxes,
            fontsize=8, color=MUTED)

    # 3. length
    ax = axes[0][2]
    xs, ys = series(records, "completions/mean_length")
    if xs:
        ax.plot(xs, ys, color=SERIES[3], linewidth=2)
    style(ax, "Completion length", "tokens")

    # 4. entropy
    ax = axes[1][0]
    xs, ys = series(records, "entropy")
    if xs:
        ax.plot(xs, ys, color=SERIES[0], linewidth=2)
    style(ax, "Policy entropy", "nats")

    # 5. grad norm -- decades, so log scale
    ax = axes[1][1]
    xs, ys = series(records, "grad_norm")
    if xs:
        ax.plot(xs, ys, color=SERIES[1], linewidth=2)
        if min(y for y in ys if y > 0) > 0:
            ax.set_yscale("log")
    style(ax, "Gradient norm", "‖g‖ (log)")

    # 6. backend agreement
    ax = axes[1][2]
    xs, ys = series(records, "sampling/importance_sampling_ratio/mean")
    if xs:
        ax.plot(xs, ys, color=SERIES[2], linewidth=2)
        ax.axhline(1.0, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
        ax.text(xs[0], 1.0, " 1.0 = backends agree", fontsize=8,
                color=MUTED, va="bottom")
    style(ax, "Importance sampling ratio", "vLLM / trainer")

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"wrote {args.out}")

    final = records[-1]
    print("\nfinal step:")
    for key in ("reward", "rewards/math/mean", "rewards/code/mean",
                "frac_reward_zero_std", "completions/mean_length", "entropy"):
        if key in final:
            print(f"  {key:32s} {final[key]:.4f}")


if __name__ == "__main__":
    main()
