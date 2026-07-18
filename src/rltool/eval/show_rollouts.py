"""Inspect rollout trajectories saved during training.

    # code rollouts that scored 1.0, late in training
    python -m rltool.eval.show_rollouts --task code --reward 1 --step 200 -n 3

    # everything that scored 0 at step 20, to see early failure modes
    python -m rltool.eval.show_rollouts --task code --reward 0 --step 20 -n 5

    # what changed: same filter at two points in the run
    python -m rltool.eval.show_rollouts --task code --reward 1 --step 10 -n 2
    python -m rltool.eval.show_rollouts --task code --reward 1 --step 190 -n 2

TRL writes one parquet per logging step to <output_dir>/completions when
`log_completions=True`. Those files are the ground truth for what the policy
actually did -- reward curves say a number moved, these say what the model wrote.

Reading them by hand is the reward-hacking check from PLAN.md section 9 risk #4:
a policy that games the verifier still produces a rising curve, and the only way
to catch it is to look at high-reward completions and ask whether they deserve it.
"""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

DEFAULT_DIR = Path("results/grpo_latest/completions")


def describe_run(directory: Path) -> str:
    """Identify which training run wrote these completions.

    Rollouts are evidence; evidence without provenance is not evidence. The run_id
    comes from the sibling run_config.json, and the mtime spread is checked because
    a fixed output_dir lets two runs interleave files in one directory with no
    other visible sign.
    """
    import json
    from datetime import datetime

    lines = []
    config_path = directory.parent / "run_config.json"
    if config_path.exists():
        cfg = json.loads(config_path.read_text())
        lines.append(
            f"run_id={cfg.get('run_id') or 'UNSTAMPED'}  "
            f"started={cfg.get('started_at') or '?'}  "
            f"seed={cfg.get('seed')}  steps={cfg.get('max_steps')}  "
            f"G={cfg.get('num_generations')}"
        )
    else:
        lines.append("no run_config.json beside completions/ -- provenance unknown")

    files = sorted(directory.glob("completions_*.parquet"))
    if files:
        times = sorted(f.stat().st_mtime for f in files)
        span = times[-1] - times[0]
        first = datetime.fromtimestamp(times[0]).strftime("%H:%M:%S")
        last = datetime.fromtimestamp(times[-1]).strftime("%H:%M:%S")
        lines.append(f"{len(files)} files written {first}-{last} (span {span/60:.1f} min)")
        # A gap far larger than the typical inter-file interval means these files
        # were not all written by one continuous run.
        gaps = [b - a for a, b in zip(times, times[1:])]
        if gaps:
            biggest = max(gaps)
            typical = sorted(gaps)[len(gaps) // 2]
            if biggest > max(60.0, typical * 20):
                lines.append(
                    f"  WARNING: {biggest/60:.1f} min gap between consecutive files "
                    f"(typical {typical:.1f}s) -- this directory may mix runs"
                )
    return "\n".join("# " + line for line in lines)


def load(directory: Path, step: int | None) -> tuple:
    import pandas as pd

    files = sorted(directory.glob("completions_*.parquet"))
    if not files:
        raise SystemExit(f"no completion files in {directory}")
    if step is not None:
        # File N corresponds to logging step N (1-indexed); clamp to what exists.
        index = min(max(step, 1), len(files)) - 1
        files = [files[index]]
    frames = [pd.read_parquet(f) for f in files]
    return pd.concat(frames, ignore_index=True), files


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--step", type=int, default=None,
                        help="logging step to read; default = all steps")
    parser.add_argument("--task", choices=["code", "math", "any"], default="any")
    parser.add_argument("--reward", type=float, default=None,
                        help="only rollouts with this reward (0 or 1)")
    parser.add_argument("-n", type=int, default=3)
    parser.add_argument("--full", action="store_true", help="do not truncate")
    parser.add_argument("--columns", action="store_true", help="list columns and exit")
    args = parser.parse_args()

    frame, files = load(args.dir, args.step)
    if args.columns:
        print(f"{len(files)} file(s), {len(frame)} rows")
        for column in frame.columns:
            print(f"  {column}")
        return

    prompt_col = next((c for c in ("prompt", "prompts") if c in frame.columns), None)
    completion_col = next(
        (c for c in ("completion", "completions", "response") if c in frame.columns), None
    )
    # TRL names these after the reward function ("math", "code"), not "*reward*".
    # Matching on "reward" found nothing, so --reward silently filtered on nothing.
    reward_cols = [c for c in frame.columns if c in ("math", "code")] or [
        c for c in frame.columns if "reward" in c.lower()
    ]

    # Domain is inferred from the system prompt: the two prompts differ, and this
    # avoids depending on a column TRL may or may not carry through.
    if args.task != "any" and prompt_col:
        marker = "programming problems" if args.task == "code" else "math problems"
        frame = frame[frame[prompt_col].astype(str).str.contains(marker, na=False)]

    if args.reward is not None and reward_cols:
        column = args.task if args.task in reward_cols else reward_cols[0]
        frame = frame[frame[column].astype(float) == args.reward]

    if frame.empty:
        raise SystemExit("no rollouts matched that filter")

    print(describe_run(args.dir))
    print(f"# {len(frame)} matching rollouts (showing {min(args.n, len(frame))})")
    print(f"# files: {files[0].name}" + (f" .. {files[-1].name}" if len(files) > 1 else ""))

    for i, (_, row) in enumerate(frame.head(args.n).iterrows()):
        print("\n" + "=" * 78)
        scores = {c: row[c] for c in reward_cols if c in row}
        print(f"ROLLOUT {i + 1}   {scores}")
        print("=" * 78)

        if prompt_col:
            text = str(row[prompt_col])
            # The system prompt and few-shot demo are identical every time; the
            # task is the tail, so show that rather than 2000 chars of boilerplate.
            print("\n--- TASK (tail of prompt) ---")
            print(textwrap.indent(text[-700:] if not args.full else text, "  "))

        if completion_col:
            text = str(row[completion_col])
            print("\n--- ROLLOUT ---")
            print(textwrap.indent(text if args.full else text[:2500], "  "))


if __name__ == "__main__":
    main()
