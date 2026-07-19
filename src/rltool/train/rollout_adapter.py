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
            if len(token_logprobs) != len(completion.token_ids):
                token_logprobs = [0.0] * len(completion.token_ids)
            results.append(
                GenOutput(
                    token_ids=list(completion.token_ids),
                    text=completion.text,
                    finish_reason=completion.finish_reason or "stop",
                    logprobs=token_logprobs,
                )
            )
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
    max_repair_turns: int = 0,
    show_first_test: bool = False,
):
    """Return a `rollout_func` closure for GRPOTrainer."""

    def rollout_func(prompts: list, trainer: Any) -> dict:
        # Re-roll the public/held-out split for this step. Set here, before any
        # rollout runs, because BOTH the tests shown to the model (via
        # run_public_tests inside the engine) and the tests it is graded on (via
        # split_tests in the reward func) read this one value. Setting it once per
        # step is what keeps those two in agreement; if they disagreed the model
        # would be shown an assert and then graded on a set containing it.
        #
        # Constant within the step, so the G rollouts of a prompt share a split
        # and their rewards stay comparable -- which is what GRPO's advantage
        # baseline requires.
        from rltool.rewards.code_reward import set_split_salt

        set_split_salt(int(getattr(trainer.state, "global_step", 0)))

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
            max_repair_turns=max_repair_turns,
        )

        # Do NOT expand by num_generations here. GRPOTrainer's train sampler
        # already repeats every prompt G times before the batch reaches this
        # function, so `prompts` arrives pre-expanded and we owe exactly one
        # rollout per entry. Expanding again returns G x too many rows, and the
        # symptom is not a shape error -- it is
        #   torch.AcceleratorError: CUDA error: device-side assert triggered
        # raised much later inside shuffle_sequence_dict's `v[permutation]`,
        # because the permutation indexes past the end of the tensor.
        prompt_ids: list[list[int]] = []
        keys: list[str] = []
        for prompt in prompts:
            text = _prompt_text(prompt)
            example = examples_by_prompt[text]
            prompt_ids.append(
                apply_chat_template_ids(
                    tokenizer,
                    [{"role": "system", "content": protocol.system_prompt(example.task_type)}]
                    + protocol.few_shot_messages(example.task_type)
                    + [{"role": "user", "content": example.prompt(show_first_test)}],
                )
            )
            keys.append(text)

        code_tasks = [
            examples_by_prompt[k].to_code_task()
            if examples_by_prompt[k].task_type == 'code' else None
            for k in keys
        ]
        rollouts = engine.generate(prompt_ids, temperature=trainer.args.temperature,
                                   code_tasks=code_tasks)

        # Publish the rollout phase split into TRL's metric stream, so the log
        # carries it next to step_time. Backward time is then step_time minus
        # rollout_s: TRL times the whole step but nothing inside it, and without
        # this every speedup decision is a guess about which phase dominates.
        #
        # Best-effort: a metrics-API change in TRL must not take down training.
        # No timing/backward_s key: TRL times the whole step but nothing inside it,
        # so backward is derived at READ time as step_time - timing/rollout_s.
        # Emitting a null placeholder for it would look like broken instrumentation.
        try:
            for key in ("rollout_s", "generate_s", "sandbox_s", "repair_s", "turns"):
                trainer._metrics["train"][f"timing/{key}"].append(
                    float(engine.timings[key])
                )
        except Exception:  # noqa: BLE001 -- instrumentation is never load-bearing
            pass

        # Fail loudly and locally if this invariant ever breaks again, rather than
        # letting it resurface as an async CUDA assert with a useless stack.
        if len(rollouts) != len(prompts):
            raise RuntimeError(
                f"rollout_func must return one rollout per prompt: got "
                f"{len(rollouts)} for {len(prompts)} prompts"
            )

        # Read from the Rollout, which now carries per-token sampling logprobs
        # propagated through every turn. The previous version read `.logprobs`
        # off the Rollout with getattr while it was only ever set on GenOutput,
        # so every value silently fell back to 0.0 -- i.e. "probability 1.0 for
        # every token". TRL's importance-sampling correction then ran on ratios
        # of ~1e-4 instead of ~1.0, quietly scaling the gradient by garbage.
        logprobs = [list(r.completion_logprobs) for r in rollouts]
        for i, rollout in enumerate(rollouts):
            need = len(rollout.completion_ids)
            values = logprobs[i]
            if len(values) != need:
                values = (values + [0.0] * need)[:need]
            logprobs[i] = values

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
