"""GRPO training with a code-execution tool.

    python -m rltool.train.grpo --config configs/grpo_1.5b.yaml

Design: TRL owns the trainer, the colocated vLLM engine and weight syncing; this
project owns the rollout loop, the sandbox, the rewards and the eval. The seam is
`rollout_adapter.build_rollout_func`.

Math and code rewards are registered as two separate functions, each returning
None (-> NaN, aggregated with nanmean by TRL) for examples of the other domain.
That costs nothing and gives per-domain reward curves, which is what makes a flat
overall curve diagnosable: math and code frequently move in opposite directions
early in training.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rltool.data.prepare import read_parquet
from rltool.data.schema import Example
from rltool.rewards.code_reward import grade_code_batch
from rltool.rewards.math_reward import grade_math
from rltool.sandbox.client import SandboxClient
from rltool.tools.protocol import get_protocol
from rltool.train.rollout_adapter import build_rollout_func


class _AsyncRunner:
    """Persistent event loop for sandbox calls made from synchronous reward funcs."""

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, daemon=True).start()

    def run(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result()


# Credit for a correct solution recovered from <python> when the model never
# emitted <solution>. Set to FULL credit: correctness is the objective, and the
# format is a means to measure it, not a thing to optimise for its own sake.
#
# Measured on run 20260719_122003Z: 18.1% of code rollouts scored 0 with no
# <solution>, and 45% of those contained code passing the full suite -- 7.5pp of
# the code signal discarded. At 1.0 all of that is recovered.
#
# The cost, stated because it is real: answer rate went 45% -> 99% across training
# while only <solution> counted, and paying the same for an unformatted answer
# removes that pressure. Watch `answer rate` in the next run's evals -- if strict
# accuracy falls while lenient holds, the format contract is eroding and this is
# why. 0.5 splits the difference if that happens.
CODE_FALLBACK_CREDIT = 1.0


def build_reward_funcs(
    examples_by_prompt: dict[str, Example],
    protocol,
    sandbox: SandboxClient,
    runner: _AsyncRunner,
):
    def _examples(rollout_key):
        return [examples_by_prompt[k] for k in rollout_key]

    def math_reward_func(completions, rollout_key=None, rollout_text=None, **kwargs):
        rewards: list[float | None] = []
        for key, text in zip(rollout_key, rollout_text):
            example = examples_by_prompt[key]
            if example.task_type != "math":
                rewards.append(None)  # scored by the code function instead
                continue
            answer = protocol.extract_answer(text, "math")
            rewards.append(1.0 if grade_math(answer, example.answer or "").correct else 0.0)
        return rewards

    def code_reward_func(completions, rollout_key=None, rollout_text=None, **kwargs):
        rewards: list[float | None] = [None] * len(rollout_key)
        indices, tasks, codes = [], [], []
        fallback: set[int] = set()   # graded from <python>, not <solution>
        for i, (key, text) in enumerate(zip(rollout_key, rollout_text)):
            example = examples_by_prompt[key]
            if example.task_type != "code":
                continue
            indices.append(i)
            # Grade on ALL of the task's tests, including the one the repair turn
            # showed. Same basis as evaluation (eval/harness.py), so the training
            # reward and the reported benchmark number mean the same thing.
            #
            # This used to grade the held-out remainder only, on the reasoning that
            # an assertion message names its input and expected value, so grading
            # the shown test rewards memorising what the model was just told. Two
            # things retired that argument:
            #
            #   * The public test is now sampled per step (code_reward.split_tests
            #     keys on task_id AND the step salt), so there is no fixed target
            #     to special-case -- next step a different test is public.
            #   * Grading is all-or-nothing. Passing the shown test alone scores
            #     zero; the solution must pass every other test regardless, and a
            #     rollout that does needed no help from the leak.
            #
            # What it buys: the reward rests on the full suite rather than N-1
            # (3 asserts instead of 2 on MBPP, ~7 instead of ~6 on HumanEval), and
            # train/eval can no longer disagree about what "correct" means.
            tasks.append(example.to_code_task())
            # Fall back to the executed <python> block when no <solution> was
            # emitted, at FULL credit (see CODE_FALLBACK_CREDIT).
            #
            # Measured on run 20260719_122003Z: 18.1% of code rollouts scored 0
            # with no <solution> at all, and 45% of those contained code that
            # passes the full suite -- 7.5pp of the code signal, discarded.
            # Without the fallback GRPO cannot tell "wrote correct code, forgot
            # the tag" from "wrote wrong code"; both are 0, so the gradient
            # carries no information about the difference.
            #
            code = protocol.extract_answer(text, "code")
            if code is None:
                code = protocol.extract_answer(text, "code", lenient=True)
                if code is not None:
                    fallback.add(i)
            codes.append(code)
        if indices:
            verdicts = runner.run(grade_code_batch(sandbox, tasks, codes))
            for i, verdict in zip(indices, verdicts):
                rewards[i] = verdict.reward * (
                    CODE_FALLBACK_CREDIT if i in fallback else 1.0)
        return rewards

    math_reward_func.__name__ = "math"
    code_reward_func.__name__ = "code"
    return [math_reward_func, code_reward_func]


def load_config(path: Path | None, overrides: dict) -> dict:
    config: dict[str, Any] = {}
    if path:
        import yaml

        config = yaml.safe_load(path.read_text()) or {}
    config.update({k: v for k, v in overrides.items() if v is not None})
    return config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num-generations", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume-from", default=None,
                        help="path to a checkpoint-N directory to resume from. "
                             "Restores optimizer, LR schedule, RNG and step count "
                             "from trainer_state.json -- not just the weights.")
    parser.add_argument("--run-id", default=None,
                        help="run identifier; defaults to a UTC timestamp. Recorded "
                             "in run_config.json so a checkpoint can be traced back "
                             "to the log that produced it.")
    args = parser.parse_args()

    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%SZ")

    config = load_config(
        args.config,
        {
            "model": args.model,
            "data": str(args.data) if args.data else None,
            "output_dir": args.output_dir,
            "max_steps": args.max_steps,
            "seed": args.seed,
            "num_generations": args.num_generations,
            "limit": args.limit,
            "resume_from": args.resume_from,
        },
    )

    model_name = config.get("model", "Qwen/Qwen2.5-1.5B-Instruct")
    data_path = Path(config.get("data", "data/train.parquet"))
    # Timestamped by default so runs never overwrite each other's checkpoints or
    # saved completions. Without this, results/grpo/completions can silently hold
    # a mix of runs and there is no way to tell which produced a given rollout.
    # results/grpo_latest points at the newest run so downstream paths stay stable.
    output_dir = config.get("output_dir") or f"results/grpo_{run_id}"
    seed = int(config.get("seed", 0))

    from datasets import Dataset
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    print(f"==> loading data from {data_path}")
    examples = read_parquet(data_path)
    if config.get("limit"):
        examples = examples[: int(config["limit"])]

    # Rebalance the math/code mix by subsampling the majority domain.
    #
    # The natural mix is 13131 math / 5998 code (69/31), so ~31% of each update's
    # gradient comes from code. code_fraction: 0.5 downsamples math to match the
    # code count, raising code's share of the update ~1.6x.
    #
    # Note what this does NOT fix. Measured over the first 64 steps of run
    # 20260719_031952Z, code carried MORE within-group variance than math
    # (std 0.439 vs 0.491 late, and P(all 8 rollouts identical) = 4.0% for code
    # vs 1.1% for math). Code groups were already producing gradient nearly every
    # step; they were simply learning ~3x slower (+0.068 vs +0.208 over the run).
    # So this buys more code steps, not more signal per step, and it spends math
    # data -- the half that was working -- to do it.
    #
    # Subsampling is seeded and takes a contiguous stride rather than a shuffle so
    # the same config always yields the same subset.
    code_fraction = config.get("code_fraction")
    if code_fraction:
        import random

        target = float(code_fraction)
        code = [e for e in examples if e.task_type == "code"]
        math = [e for e in examples if e.task_type == "math"]
        # keep every code example; trim math to hit the ratio
        want_math = int(len(code) * (1 - target) / target) if target > 0 else len(math)
        if want_math < len(math):
            rng = random.Random(seed)
            math = rng.sample(math, want_math)
        examples = code + math
        rng = random.Random(seed)
        rng.shuffle(examples)
        print(f"    rebalanced to code_fraction={target}: "
              f"{len(code)} code + {len(math)} math = {len(examples)}")

    # EvalPlus-style prompting: show the FIRST test in the question. Must be read
    # BEFORE examples_by_prompt is built -- that dict is keyed by the rendered
    # prompt text and the rollout adapter looks examples up by the same string, so
    # the two must render identically or every lookup raises KeyError.
    show_first_test = bool(config.get("evalplus_prompt", False))

    # The prompt text is the join key back to the Example, so duplicates would
    # silently mis-score. Drop them rather than let the dict last-write-wins.
    examples_by_prompt: dict[str, Example] = {}
    for example in examples:
        examples_by_prompt.setdefault(example.prompt(show_first_test), example)
    unique = list(examples_by_prompt)
    dropped = len(examples) - len(unique)
    print(f"    {len(unique)} unique prompts ({dropped} duplicates dropped)")

    dataset = Dataset.from_dict({"prompt": unique})

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # Every prompt knob is read from config and recorded in run_config.json.
    # Previously few_shot and reason_first fell through to their defaults and were
    # never written down, so the only way to establish which prompt produced a
    # checkpoint was to parse the saved completions parquet.
    protocol = get_protocol(
        config.get("protocol", "fenced"),
        int(config.get("max_tool_calls", 3)),
        few_shot=bool(config.get("few_shot", True)),
        reason_first=bool(config.get("reason_first", False)),
        # Tied to the same config key that enables the loop, so the prompt and
        # the mechanism can never disagree about whether repair happens.
        repair=int(config.get("max_repair_turns", 0)) > 0,
        adaptive=bool(config.get("adaptive_tool", False)),
        code_no_tool=bool(config.get("code_no_tool", False)),
    )
    sandbox = SandboxClient(uds=config.get("sandbox_uds", "/run/rltool/exec.sock"))
    runner = _AsyncRunner()

    # Pass@k reward reweighting (optional; off unless `pass_at_k` is set). A
    # positive per-prompt scalar on the reward -- up-weighting hard prompts,
    # down-weighting easy ones -- that turns the pass@1 objective into pass@k.
    # It has an effect ONLY without per-group std normalisation, so it forces
    # scale_rewards="none" (see rltool.train.reweight). Enforced here so the run
    # never silently trains a no-op.
    pass_at_k = int(config.get("pass_at_k", 0) or 0)
    scale_rewards = config.get("scale_rewards", "none" if pass_at_k else "group")
    if pass_at_k and scale_rewards != "none":
        raise SystemExit(
            "pass_at_k requires scale_rewards: none -- with std normalisation the "
            "per-prompt factor cancels and the reweight is a silent no-op."
        )

    training_args = GRPOConfig(
        output_dir=output_dir,
        seed=seed,
        # --- GRPO ---
        num_generations=int(config.get("num_generations", 8)),
        beta=float(config.get("beta", 0.0)),
        temperature=float(config.get("temperature", 1.0)),
        loss_type=config.get("loss_type", "dapo"),
        scale_rewards=scale_rewards,
        # --- optimisation ---
        learning_rate=float(config.get("learning_rate", 1e-6)),
        per_device_train_batch_size=int(config.get("per_device_train_batch_size", 8)),
        gradient_accumulation_steps=int(config.get("gradient_accumulation_steps", 4)),
        max_steps=int(config.get("max_steps", 200)),
        warmup_steps=int(config.get("warmup_steps", 5)),
        max_grad_norm=float(config.get("max_grad_norm", 1.0)),
        bf16=True,
        gradient_checkpointing=bool(config.get("gradient_checkpointing", True)),
        # --- generation ---
        max_completion_length=int(config.get("max_completion_tokens", 2048)),
        # TRL 1.8 has no `max_prompt_length`; prompt budget is expressed through
        # the engine's context window instead. Verified against
        # dataclasses.fields(GRPOConfig) rather than the docs.
        vllm_max_model_length=int(config.get("max_model_len", 4096)),
        use_vllm=True,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=float(config.get("vllm_gpu_fraction", 0.30)),
        # --- logging ---
        logging_steps=int(config.get("logging_steps", 1)),
        save_steps=int(config.get("save_steps", 50)),
        save_total_limit=int(config.get("save_total_limit", 2)),
        log_completions=True,
        report_to=config.get("report_to", "none"),
    )

    rollout_func = build_rollout_func(
        protocol=protocol,
        sandbox=sandbox,
        tokenizer=tokenizer,
        examples_by_prompt=examples_by_prompt,
        max_tool_calls=int(config.get("max_tool_calls", 3)),
        max_completion_tokens=int(config.get("max_completion_tokens", 2048)),
        max_tokens_per_turn=int(config.get("max_tokens_per_turn", 1024)),
        tool_timeout_s=float(config.get("tool_timeout_s", 5.0)),
        max_repair_turns=int(config.get("max_repair_turns", 0)),
        show_first_test=show_first_test,
    )

    trainer_kwargs = dict(
        model=model_name,
        reward_funcs=build_reward_funcs(examples_by_prompt, protocol, sandbox, runner),
        args=training_args,
        train_dataset=dataset,
        rollout_func=rollout_func,
    )
    if pass_at_k:
        # Lazy import: keeps the extra TRL-coupled module off the default path.
        from rltool.train.passatk_trainer import PassAtKGRPOTrainer

        trainer = PassAtKGRPOTrainer(pass_at_k_max=pass_at_k, **trainer_kwargs)
    else:
        trainer = GRPOTrainer(**trainer_kwargs)

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    # run_id ties this checkpoint to results/logs/train_<run_id>.log.
    record = dict(config, run_id=run_id,
                  started_at=datetime.now(timezone.utc).isoformat(),
                  pass_at_k=pass_at_k, scale_rewards=scale_rewards)
    # Resolved prompt settings, including defaults the config did not name, so a
    # checkpoint can always be traced to the exact prompt that trained it.
    record["prompt"] = {
        "protocol": protocol.name,
        "few_shot": getattr(protocol, "few_shot", None),
        "reason_first": getattr(protocol, "reason_first", None),
        "evalplus_prompt": show_first_test,
        "adaptive_tool": bool(config.get("adaptive_tool", False)),
        "code_no_tool": bool(config.get("code_no_tool", False)),
        "code_fraction": code_fraction,
        "max_tool_calls": protocol.max_calls,
        "system_prompt_math": protocol.system_prompt("math"),
        "system_prompt_code": protocol.system_prompt("code"),
        "few_shot_turns_math": len(protocol.few_shot_messages("math")),
        "few_shot_turns_code": len(protocol.few_shot_messages("code")),
    }
    (Path(output_dir) / "run_config.json").write_text(json.dumps(record, indent=2, default=str))

    print(f"==> run {run_id}: {training_args.max_steps} steps, "
          f"G={training_args.num_generations}, seed={seed}")
    if pass_at_k:
        print(f"    pass@k reweighting ON (k={pass_at_k}, scale_rewards=none)")
    # resume_from_checkpoint restores the optimizer moments, the LR schedule
    # position and the RNG state, not only the weights. Loading the checkpoint as
    # `model:` instead would silently restart AdamW from zero and re-run warmup,
    # which is a different experiment wearing the same name.
    trainer.train(resume_from_checkpoint=config.get("resume_from"))
    trainer.save_model(output_dir)

    latest = Path("results/grpo_latest")
    if latest.is_symlink() or latest.exists():
        latest.unlink()
    latest.symlink_to(Path(output_dir).resolve(), target_is_directory=True)
    print(f"==> saved to {output_dir}  (results/grpo_latest -> {output_dir})")


if __name__ == "__main__":
    main()
