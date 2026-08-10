"""Focused step/reward curve for one GRPO run.

Self-contained (stdlib parser inline, palette inline) so it can run under any
python that has matplotlib -- here /opt/rltool/venv/bin/python -- without importing
the rltool package or its heavy training deps, and without touching the running
training env (which has no matplotlib installed).

    <python-with-mpl> scripts/_plot_reward.py <train.log> <out.png>
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

LOG = Path(sys.argv[1])
OUT = Path(sys.argv[2])

# Same palette plot_curves.py uses (CVD-safe categorical slots).
SERIES = ["#2a78d6", "#008300", "#e87ba4", "#eda100"]
INK, MUTED, GRID = "#1a1a19", "#6b6a63", "#e4e3dd"

LOG_DICT = re.compile(r"\{'loss':.*?'epoch': '[^']*'\}")


def parse_log(text):
    records = []
    for m in LOG_DICT.finditer(text):
        try:
            raw = ast.literal_eval(m.group(0))
        except (ValueError, SyntaxError):
            continue
        row = {}
        for k, v in raw.items():
            try:
                row[k] = float(v)
            except (TypeError, ValueError):
                pass
        if row:
            records.append(row)
    return records


def series(records, key):
    xs, ys = [], []
    for i, row in enumerate(records, start=1):  # logging_steps=1 -> index == step
        if key in row:
            xs.append(i)
            ys.append(row[key])
    return xs, ys


def smooth(ys, w=10):
    out = []
    for i in range(len(ys)):
        lo = max(0, i - w + 1)
        out.append(sum(ys[lo:i + 1]) / (i - lo + 1))
    return out


records = parse_log(LOG.read_text(errors="replace"))
if not records:
    raise SystemExit(f"no metric records in {LOG}")
print(f"parsed {len(records)} logged steps")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
})

fig, ax = plt.subplots(figsize=(10, 5.5))
for key, label, color in [
    ("reward", "overall reward", SERIES[0]),
    ("rewards/math/mean", "math", SERIES[1]),
    ("rewards/code/mean", "code", SERIES[3]),
]:
    xs, ys = series(records, key)
    if not xs:
        continue
    ax.plot(xs, ys, color=color, linewidth=0.9, alpha=0.22)           # raw per-step
    ax.plot(xs, smooth(ys), color=color, linewidth=2.3, label=label)  # 10-step MA

ax.set_ylim(0, 1)
ax.set_xlim(left=1)
ax.set_xlabel("step")
ax.set_ylabel("mean reward")
ax.grid(True, color=GRID, linewidth=0.8, alpha=0.9)
ax.set_axisbelow(True)
n = len(records)
ax.set_title(f"GRPO reward vs step  —  run 20260720_210525Z  ({n} steps, complete)",
             fontsize=12, color=INK, loc="left", pad=10)
ax.legend(frameon=False, loc="lower right", labelcolor=MUTED)
ax.text(0.01, 0.02, "faint = per-step, bold = 10-step moving average",
        transform=ax.transAxes, fontsize=8, color=MUTED)

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.tight_layout()
fig.savefig(OUT, dpi=150, bbox_inches="tight")
print(f"wrote {OUT}")

final = records[-1]
print("final:", {k: round(final[k], 4) for k in
                 ("reward", "rewards/math/mean", "rewards/code/mean",
                  "frac_reward_zero_std", "entropy") if k in final})
