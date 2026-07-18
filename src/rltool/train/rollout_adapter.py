"""The only trainer-coupled module in the project.

Everything else -- sandbox, tool protocol, rollout loop, rewards, data, eval --
has no TRL import. If TRL's API moves or the trainer is swapped, this file is the
blast radius. That was a deliberate structural choice (PLAN.md section 1).

Two facts about TRL 1.8.0 that this adapter depends on, both verified against the
installed source rather than the docs:

  1. `rollout_func(prompts, trainer)` must return `prompt_ids`, `completion_ids`
     and `logprobs`. Any other key is forwarded to the reward functions as a
     keyword argument.
  2. The key `env_mask` is special: GRPOTrainer pops it and treats it as
     `tool_mask`, folding it into the loss mask
     (`loss_mask = completion_mask * tool_mask`) and using it to count completion
     length. That is the hook that keeps sandbox output out of the gradient.
"""

from __future__ import annotations

from typing import Any

from rltool.data.schema import Example
from rltool.sandbox.client import SandboxClient
from rltool.tools.chat import apply_chat_template_ids
from rltool.tools.loop import GenOutput, ToolRolloutEngine
from rltool.tools.protocol import ToolProtocol


class TRLVLLMBackend:
    """Drives TRL's colocated vLLM engine with our own SamplingParams.

    TRL's `VLLMGeneration.generate` fixes sampling at construction time and has no
    per-call stop sequences, which a multi-turn loop needs (generation must halt
    at `</python>` so the tool can run). We therefore reach through to the raw
    `LLM` handle. Weight syncing still belongs to TRL: it calls `sync_weights()`
    before invoking `rollout_func`, so the engine is already current here.
    """

    def __init__(self, vllm_generation: Any, temperature: float, logprobs: bool = True):
        self.vllm_generation = vllm_generation
        self.temperature = temperature
        self.want_logprobs = logprobs

    @property
    def llm(self):
        llm = getattr(self.vllm_generation, "llm", None)
        if llm is None:
            raise RuntimeError(
                "TRL's VLLMGeneration has no `llm` handle. This adapter requires "
                "vllm_mode='colocate'; server mode needs a second GPU."
            )
        return llm

    def generate(
        self,
        prompt_token_ids: list[list[int]],
        stop: list[str],
        max_tokens: int,
        temperature: float,
        seed: int | None = None,
    ) -> list[GenOutput]:
        from vllm import SamplingParams

        params = SamplingParams(
            temperature=self.temperature if temperature is None else temperature,
            top_p=1.0,
            max_tokens=max_tokens,
            stop=stop,
            # The stop string is model-generated: it must stay in the output both
            # for tool-call parsing and because it is a token we train on.
            include_stop_str_in_output=True,
            logprobs=0 if self.want_logprobs else None,
        )
        outputs = self.llm.generate(
            [{"prompt_token_ids": list(ids)} for ids in prompt_token_ids],
            params,
            use_tqdm=False,
        )
        results = []
        for output in outputs:
            completion = output.outputs[0]
            token_logprobs = []
            if self.want_logprobs and completion.logprobs:
                for position, token_id in zip(completion.logprobs, completion.token_ids):
                    entry = position.get(token_id) if position else None
                    token_logprobs.append(float(entry.logprob) if entry else 0.0)
            results.append(
                GenOutput(
                    token_ids=list(completion.token_ids),
                    text=completion.text,
                    finish_reason=completion.finish_reason or "stop",
                )
            )
            results[-1].logprobs = token_logprobs  # type: ignore[attr-defined]
        return results


def build_rollout_func(
    protocol: ToolProtocol,
    sandbox: SandboxClient,
    tokenizer: Any,
    examples_by_prompt: dict[str, Example],
    max_tool_calls: int = 3,
    max_completion_tokens: int = 2048,
    max_tokens_per_turn: int = 1024,
    tool_timeout_s: float = 5.0,
):
    """Return a `rollout_func` closure for GRPOTrainer."""

    def rollout_func(prompts: list, trainer: Any) -> dict:
        backend = TRLVLLMBackend(
            trainer.vllm_generation, temperature=trainer.args.temperature
        )
        engine = ToolRolloutEngine(
            backend=backend,
            tokenizer=tokenizer,
            protocol=protocol,
            sandbox=sandbox,
            max_tool_calls=max_tool_calls,
            max_completion_tokens=max_completion_tokens,
            max_tokens_per_turn=max_tokens_per_turn,
            tool_timeout_s=tool_timeout_s,
        )

        num_generations = trainer.args.num_generations
        prompt_ids: list[list[int]] = []
        keys: list[str] = []
        for prompt in prompts:
            text = _prompt_text(prompt)
            example = examples_by_prompt[text]
            ids = apply_chat_template_ids(
                tokenizer,
                [{"role": "system", "content": protocol.system_prompt(example.task_type)}]
                + protocol.few_shot_messages(example.task_type)
                + [{"role": "user", "content": example.prompt()}],
            )
            # GRPO needs a group of G samples per prompt to form its advantage
            # baseline; expand here since we own generation.
            for _ in range(num_generations):
                prompt_ids.append(list(ids))
                keys.append(text)

        rollouts = engine.generate(prompt_ids, temperature=trainer.args.temperature)

        logprobs = [
            getattr(r, "logprobs", None) or [0.0] * len(r.completion_ids) for r in rollouts
        ]
        # Pad/trim: tool-result tokens carry no sampled logprob. They are masked
        # out of the loss by env_mask, so the placeholder value is never used.
        for i, rollout in enumerate(rollouts):
            need = len(rollout.completion_ids)
            values = logprobs[i]
            if len(values) < need:
                values = values + [0.0] * (need - len(values))
            logprobs[i] = values[:need]

        return {
            "prompt_ids": [r.prompt_ids for r in rollouts],
            "completion_ids": [r.completion_ids for r in rollouts],
            "logprobs": logprobs,
            # Consumed by GRPOTrainer as tool_mask -> loss mask.
            "env_mask": [r.completion_mask for r in rollouts],
            # Forwarded to the reward functions as kwargs.
            "rollout_key": keys,
            "rollout_text": [r.text for r in rollouts],
            "num_tool_calls": [r.num_tool_calls for r in rollouts],
            "tool_errors": [r.tool_errors for r in rollouts],
        }

    return rollout_func


def _prompt_text(prompt: Any) -> str:
    """GRPOTrainer may hand back either a raw string or chat messages."""
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list) and prompt:
        return prompt[-1].get("content", "")
    return str(prompt)
