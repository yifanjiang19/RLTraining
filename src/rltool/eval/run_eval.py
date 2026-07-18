"""Evaluate a checkpoint on the held-out benchmarks.

    python -m rltool.eval.run_eval --model Qwen/Qwen2.5-1.5B-Instruct \
        --out results/base.json --arms both

Produces the 2x2 the writeup needs: {base, trained} x {no-tool, tool}. Running
both arms through one harness separates "RL taught it to use the tool" from "the
tool alone helped", which is the question actually being asked.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

from rltool.data.prepare import read_parquet
from rltool.eval.harness import EvalHarness
from rltool.eval.stats import minimum_detectable_effect, wilson_ci
from rltool.proc import hard_exit
from rltool.sandbox.client import SandboxClient
from rltool.tools.loop import shutdown_runner
from rltool.tools.protocol import get_protocol

BENCHMARKS = ["gsm8k", "math500", "humaneval", "mbpp"]


def load_model(model_path: str, seed: int, gpu_fraction: float, max_len: int):
    from vllm import LLM

    return LLM(
        model=model_path,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_fraction,
        max_model_len=max_len,
        seed=seed,
        enforce_eager=False,
        disable_log_stats=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", type=Path, default=Path("data/eval"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--benchmarks", default=",".join(BENCHMARKS))
    parser.add_argument("--arms", choices=["tool", "no-tool", "both"], default="both")
    parser.add_argument("--protocol", default="fenced", choices=["fenced", "json"])
    parser.add_argument("--limit", type=int, default=None,
                        help="cap examples per benchmark (smoke tests only)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tool-calls", type=int, default=3)
    parser.add_argument("--max-completion-tokens", type=int, default=2048)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-fraction", type=float, default=0.85)
    parser.add_argument("--sandbox-uds", default="/run/rltool/exec.sock")
    parser.add_argument("--answer-reminder", action="store_true",
                        help="append a format reminder to the user turn "
                             "(ablation; changes the trained prompt)")
    parser.add_argument("--lenient", action="store_true",
                        help="DIAGNOSTIC: for math, fall back to the last number "
                             "when \\boxed{} is missing. Separates solving from "
                             "formatting; never used for the training reward.")
    parser.add_argument("--no-few-shot", action="store_true",
                        help="rules-only ablation: system prompt without the "
                             "demonstration turns")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    print(f"==> loading {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    llm = load_model(args.model, args.seed, args.gpu_fraction, args.max_model_len)

    harness = EvalHarness(
        llm=llm,
        tokenizer=tokenizer,
        protocol=get_protocol(args.protocol, args.max_tool_calls,
                              few_shot=not args.no_few_shot),
        sandbox=SandboxClient(uds=args.sandbox_uds),
        max_tool_calls=args.max_tool_calls,
        max_completion_tokens=args.max_completion_tokens,
        lenient=args.lenient,
        reminder=args.answer_reminder,
    )

    arms = [True, False] if args.arms == "both" else [args.arms == "tool"]
    results: dict = {
        "model": args.model,
        "protocol": args.protocol,
        "few_shot": not args.no_few_shot,
        "seed": args.seed,
        "temperature": args.temperature,
        "max_tool_calls": args.max_tool_calls,
        "benchmarks": {},
    }

    for name in args.benchmarks.split(","):
        path = args.data / f"{name}.parquet"
        if not path.exists():
            print(f"    !! {name}: {path} missing, skipping")
            continue
        examples = read_parquet(path)
        if args.limit:
            examples = examples[: args.limit]

        results["benchmarks"][name] = {}
        for use_tool in arms:
            arm = "tool" if use_tool else "no_tool"
            started = time.time()
            summary = harness.evaluate(
                name, examples, use_tool=use_tool,
                temperature=args.temperature, seed=args.seed,
            )
            elapsed = time.time() - started
            ci = wilson_ci(summary.correct, summary.n)
            print(
                f"    {name:10s} {arm:8s} acc={ci}  "
                f"answered={summary.answer_rate:.1%}  "
                f"tools={summary.mean_tool_calls:.2f}  "
                f"len={summary.mean_completion_tokens:.0f}  "
                f"({elapsed:.0f}s)"
            )
            results["benchmarks"][name][arm] = {
                "n": summary.n,
                "correct": summary.correct,
                "accuracy": summary.accuracy,
                "ci": [ci.low, ci.high],
                "answer_rate": summary.answer_rate,
                "mean_tool_calls": summary.mean_tool_calls,
                "mean_completion_tokens": summary.mean_completion_tokens,
                "elapsed_s": elapsed,
                "mde_unpaired": minimum_detectable_effect(summary.n),
                # Per-task outcomes are what make the paired comparison possible
                # later; without them only unpaired tests are available.
                "records": [dataclasses.asdict(r) for r in summary.records],
            }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(f"\n==> wrote {args.out}")

    # vLLM's engine-core child does not always reap cleanly, and the interpreter
    # then hangs in multiprocessing's atexit handler *after* all work is done --
    # which also strands buffered stdout. Results are already on disk here, so
    # flush and exit hard rather than wait on a shutdown that may never finish.
    shutdown_runner()
    hard_exit(0)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        # vLLM's engine-core child outlives a crashing parent and keeps holding
        # the whole GPU, so the *next* run dies at startup with a confusing
        # "less than desired GPU memory utilization". Force the process group
        # down on every exit path, not just the happy one.
        import traceback

        traceback.print_exc()
        hard_exit(1)
