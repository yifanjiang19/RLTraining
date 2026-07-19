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
from rltool.rewards.code_reward import grade_code_batch, split_tests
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


def build_reward_funcs(
    examples_by_prompt: dict[str, Example],
    protocol,
    sandbox: SandboxClient,
    runner: _AsyncRunner,
    repair_turns: int = 0,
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
        for i, (key, text) in enumerate(zip(rollout_key, rollout_text)):
            example = examples_by_prompt[key]
            if example.task_type != "code":
                continue
            indices.append(i)
            task = example.to_code_task()
            if repair_turns:
                # The public subset was shown to the model during the rollout;
                # rewarding on it would reward memorising what it was just told.
                _, task = split_tests(task)
            tasks.append(task)
            codes.append(protocol.extract_answer(text, "code"))
        if indices:
            verdicts = runner.run(grade_code_batch(sandbox, tasks, codes))
            for i, verdict in zip(indices, verdicts):
                rewards[i] = verdict.reward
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

    # The prompt text is the join key back to the Example, so duplicates would
    # silently mis-score. Drop them rather than let the dict last-write-wins.
    examples_by_prompt: dict[str, Example] = {}
    for example in examples:
        examples_by_prompt.setdefault(example.prompt(), example)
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
    )
    sandbox = SandboxClient(uds=config.get("sandbox_uds", "/run/rltool/exec.sock"))
    runner = _AsyncRunner()

    training_args = GRPOConfig(
        output_dir=output_dir,
        seed=seed,
        # --- GRPO ---
        num_generations=int(config.get("num_generations", 8)),
        beta=float(config.get("beta", 0.0)),
        temperature=float(config.get("temperature", 1.0)),
        loss_type=config.get("loss_type", "dapo"),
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
    )

    trainer = GRPOTrainer(
        model=model_name,
        reward_funcs=build_reward_funcs(examples_by_prompt, protocol, sandbox, runner,
                                        repair_turns=int(config.get('max_repair_turns', 0))),
        args=training_args,
        train_dataset=dataset,
        rollout_func=rollout_func,
    )

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    # run_id ties this checkpoint to results/logs/train_<run_id>.log.
    record = dict(config, run_id=run_id,
                  started_at=datetime.now(timezone.utc).isoformat())
    # Resolved prompt settings, including defaults the config did not name, so a
    # checkpoint can always be traced to the exact prompt that trained it.
    record["prompt"] = {
        "protocol": protocol.name,
        "few_shot": getattr(protocol, "few_shot", None),
        "reason_first": getattr(protocol, "reason_first", None),
        "max_tool_calls": protocol.max_calls,
        "system_prompt_math": protocol.system_prompt("math"),
        "system_prompt_code": protocol.system_prompt("code"),
        "few_shot_turns_math": len(protocol.few_shot_messages("math")),
        "few_shot_turns_code": len(protocol.few_shot_messages("code")),
    }
    (Path(output_dir) / "run_config.json").write_text(json.dumps(record, indent=2, default=str))

    print(f"==> run {run_id}: {training_args.max_steps} steps, "
          f"G={training_args.num_generations}, seed={seed}")
    trainer.train()
    trainer.save_model(output_dir)

    latest = Path("results/grpo_latest")
    if latest.is_symlink() or latest.exists():
        latest.unlink()
    latest.symlink_to(Path(output_dir).resolve(), target_is_directory=True)
    print(f"==> saved to {output_dir}  (results/grpo_latest -> {output_dir})")


if __name__ == "__main__":
    main()
