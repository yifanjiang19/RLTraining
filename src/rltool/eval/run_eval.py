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

# gsm_hard is NOT in the default list: it is a diagnostic, not one of the four
# benchmarks the project reports against. Request it explicitly with
# --benchmarks gsm_hard.
BENCHMARKS = ["gsm8k", "math500", "humaneval", "mbpp"]
ALL_BENCHMARKS = BENCHMARKS + ["gsm_hard"]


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


def _dump(directory: Path, name: str, arm: str, args, examples, summary) -> None:
    """Write every rollout in full, with the metadata needed to audit a verdict."""
    directory.mkdir(parents=True, exist_ok=True)
    # Filename encodes model AND prompt variant. Without the model tag, base and
    # trained runs of the same setting overwrite each other; without the variant
    # tag, reason-first overwrites plain few-shot.
    model_tag = "trained" if "/" in args.model and "grpo" in args.model else "base"
    if arm == "no_tool":
        prompt_tag = "no_tool"
    elif args.no_few_shot:
        prompt_tag = "rules_only"
    elif args.reason_first:
        prompt_tag = "reason_first"
    else:
        prompt_tag = "few_shot"
    path = directory / f"{model_tag}__{prompt_tag}__{name}.txt"
    lenient = summary.lenient_records or summary.records
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"# model={model_tag}  setting={prompt_tag}  benchmark={name}\n")
        fh.write(f"# checkpoint={args.model}\n")
        fh.write(f"# n={summary.n}  strict={summary.accuracy:.1%}  "
                 f"lenient={summary.lenient_accuracy:.1%}  seed={args.seed}\n")
        fh.write("# STRICT requires <answer></answer> ; LENIENT falls back to the "
                 "model's stated answer\n")
        for i, (ex, rec, lrec, text) in enumerate(
            zip(examples, summary.records, lenient, summary.texts)
        ):
            fh.write("\n" + "=" * 100 + "\n")
            fh.write(f"[{i}] {ex.task_id}   GOLD={ex.answer}\n")
            fh.write(f"    strict={'PASS' if rec.correct else 'FAIL'} "
                     f"(extracted={rec.extracted!r})   "
                     f"lenient={'PASS' if lrec.correct else 'FAIL'} "
                     f"(extracted={lrec.extracted!r})\n")
            fh.write(f"    tool_calls={rec.num_tool_calls}  tool_errors={rec.tool_errors}  "
                     f"tokens={rec.completion_tokens}  finish={rec.finish_reason}\n")
            fh.write("-" * 100 + "\nQUESTION:\n" + ex.question.strip() + "\n")
            fh.write("-" * 100 + "\nROLLOUT:\n" + text.strip() + "\n")
            word = lambda ok: "CORRECT" if ok else "WRONG  "
            fh.write("-" * 100 + "\n")
            fh.write(f"VERDICT   strict = {word(rec.correct)}   "
                     f"lenient = {word(lrec.correct)}\n")
            fh.write(f"          gold = {ex.answer}\n")
            fh.write(f"          strict extracted  = {rec.extracted!r}\n")
            fh.write(f"          lenient extracted = {lrec.extracted!r}\n")
    print(f"    dumped {summary.n} rollouts -> {path}")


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
    parser.add_argument("--samples", type=int, default=1,
                        help="pass@k: draw N samples per problem and report the "
                             "fraction of problems solved by AT LEAST ONE of them. "
                             "N=1 keeps greedy pass@1. For N>1 the seed is forced "
                             "to None (a fixed seed decodes identical prompts "
                             "identically, collapsing pass@k to pass@1) and, if "
                             "--temperature is 0, it is raised to 0.8 for diversity.")
    parser.add_argument("--max-tool-calls", type=int, default=3)
    parser.add_argument("--max-completion-tokens", type=int, default=2048)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-fraction", type=float, default=0.85)
    parser.add_argument("--sandbox-uds", default="/run/rltool/exec.sock")
    parser.add_argument("--reason-first", action="store_true",
                        help="ablation: prompt and demos that reason before "
                             "computing, instead of 'do not reason at length'")
    parser.add_argument("--dump-rollouts", type=Path, default=None,
                        help="directory to write full rollout trajectories as .txt")
    parser.add_argument("--answer-reminder", action="store_true",
                        help="append a format reminder to the user turn "
                             "(ablation; changes the trained prompt)")
    parser.add_argument("--no-tool-prompt", action="store_true",
                        help="use the no-tool SYSTEM PROMPT (\"You cannot run "
                             "code\") while keeping the tool arm's engine and "
                             "repair budget. Isolates feedback from tool access.")
    parser.add_argument("--code-no-tool", action="store_true",
                        help="code only: use the no-tool system prompt and no "
                             "demos, while the engine keeps its budget. Pairs "
                             "with --adaptive-tool for a per-domain prompt.")
    parser.add_argument("--adaptive-tool", action="store_true",
                        help="math only: instruct and demonstrate calling Python "
                             "ONLY when the arithmetic warrants it, instead of "
                             "always. Code rules are unchanged.")
    parser.add_argument("--evalplus-prompt", action="store_true",
                        help="EvalPlus-style MBPP prompt: description + FIRST assert "
                             "in a docstring. Matches the protocol behind published "
                             "MBPP numbers; leaks one graded assert into the prompt.")
    parser.add_argument("--repair-turns", type=int, default=0,
                        help="after a <solution>, run the PUBLIC test subset and "
                             "let the model revise. Reward stays on held-out tests.")
    parser.add_argument("--lenient", action="store_true",
                        help="DIAGNOSTIC: for math, fall back to the last number "
                             "when <answer></answer> is missing. Separates solving from "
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
                              few_shot=not args.no_few_shot,
                              reason_first=args.reason_first,
                              repair=args.repair_turns > 0,
                              adaptive=args.adaptive_tool,
                              code_no_tool=args.code_no_tool),
        sandbox=SandboxClient(uds=args.sandbox_uds),
        max_tool_calls=args.max_tool_calls,
        max_completion_tokens=args.max_completion_tokens,
        lenient=args.lenient,
        show_first_test=args.evalplus_prompt,
        no_tool_prompt=args.no_tool_prompt,
        max_repair_turns=args.repair_turns,
        reminder=args.answer_reminder,
    )

    arms = [True, False] if args.arms == "both" else [args.arms == "tool"]
    results: dict = {
        "model": args.model,
        "protocol": args.protocol,
        "few_shot": not args.no_few_shot,
        "adaptive_tool": args.adaptive_tool,
        "code_no_tool": args.code_no_tool,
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

        # pass@k: replicate each problem k times and draw independent samples.
        # A fixed seed would decode identical prompts identically (see VLLMBackend),
        # so k>1 forces seed=None and a non-zero temperature.
        k = max(1, args.samples)
        if k > 1:
            eval_examples = [e for e in examples for _ in range(k)]
            eval_seed = None
            eval_temp = args.temperature if args.temperature > 0 else 0.8
        else:
            eval_examples, eval_seed, eval_temp = examples, args.seed, args.temperature

        results["benchmarks"][name] = {}
        for use_tool in arms:
            arm = "tool" if use_tool else "no_tool"
            started = time.time()
            summary = harness.evaluate(
                name, eval_examples, use_tool=use_tool,
                temperature=eval_temp, seed=eval_seed,
            )
            elapsed = time.time() - started

            entry = {
                "n": summary.n,
                "correct": summary.correct,
                "accuracy": summary.accuracy,
                "lenient_accuracy": summary.lenient_accuracy,
                "lenient_correct": summary.lenient_correct,
                "lenient_answer_rate": summary.lenient_answer_rate,
                "answer_rate": summary.answer_rate,
                "mean_tool_calls": summary.mean_tool_calls,
                "mean_completion_tokens": summary.mean_completion_tokens,
                "elapsed_s": elapsed,
                # Per-task outcomes are what make the paired comparison possible
                # later; without them only unpaired tests are available.
                "records": [dataclasses.asdict(r) for r in summary.records],
                "lenient_records": [
                    dataclasses.asdict(r) for r in (summary.lenient_records or [])
                ],
            }

            if k > 1:
                # pass@k = fraction of problems with >=1 correct sample; the flat
                # `accuracy` above is mean pass@1 over all k*n samples. Group by
                # task_id (each problem contributed k records).
                by_task: dict[str, list[bool]] = {}
                tool_used = 0
                for r in summary.records:
                    by_task.setdefault(r.task_id, []).append(r.correct)
                    tool_used += 1 if r.num_tool_calls >= 1 else 0
                n_tasks = len(by_task)
                pass_k_correct = sum(1 for v in by_task.values() if any(v))
                pass_k = pass_k_correct / max(n_tasks, 1)
                ci = wilson_ci(pass_k_correct, n_tasks)
                entry.update({
                    "k": k, "n_tasks": n_tasks,
                    "pass_at_k": pass_k,
                    "pass_at_k_ci": [ci.low, ci.high],
                    "mean_pass_at_1": summary.accuracy,
                    "sample_tool_use_ratio": tool_used / max(summary.n, 1),
                    "mde_unpaired": minimum_detectable_effect(n_tasks),
                })
                print(
                    f"    {name:10s} {arm:8s} pass@{k}={pass_k:.1%} "
                    f"({pass_k_correct}/{n_tasks})  "
                    f"mean_pass@1={summary.accuracy:.1%}  "
                    f"tool%={entry['sample_tool_use_ratio']:.1%}  "
                    f"temp={eval_temp}  ({elapsed:.0f}s)"
                )
            else:
                ci = wilson_ci(summary.correct, summary.n)
                entry["ci"] = [ci.low, ci.high]
                entry["mde_unpaired"] = minimum_detectable_effect(summary.n)
                print(
                    f"    {name:10s} {arm:8s} strict={summary.accuracy:.1%} "
                    f"lenient={summary.lenient_accuracy:.1%}  "
                    f"answered={summary.answer_rate:.1%}  "
                    f"tools={summary.mean_tool_calls:.2f}  "
                    f"len={summary.mean_completion_tokens:.0f}  "
                    f"({elapsed:.0f}s)"
                )
            if args.dump_rollouts and summary.texts:
                _dump(args.dump_rollouts, name, arm, args, eval_examples, summary)

            results["benchmarks"][name][arm] = entry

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
