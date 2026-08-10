"""P1: 10 GRPO steps of Qwen3.5-9B on real SWE-smith tasks, full-parameter.

This is a PLUMBING test, not a learning experiment. It exists to prove five
things that have never run together on this host, each of which fails silently:

  1. full-parameter FSDP2 (bf16 compute, fp32 master + fp32 AdamW state) actually
     steps at 9B -- P0 measured fwd/bwd in isolation, not inside a trainer;
  2. the full 9.41B weight sync to a COLOCATED vLLM engine every step (with LoRA
     you push a small adapter; here it is every parameter);
  3. the chunked LM head path at vocab 248,320;
  4. TRL 1.8 <-> vLLM 0.25.1 importance sampling -- the exact seam that produced
     this project's silent-logprob corruption (LEARNING L27), which is why
     `importance_sampling_ratio` is the pass criterion rather than the reward;
  5. the containerised SWE reward under real GRPO concurrency (G rollouts of the
     same prompt graded simultaneously -- already caught one workdir race there).

Single-turn on purpose: the model sees the bug report plus the post-injection
file bodies and emits one unified diff. The multi-turn shell is P3/P4; putting it
here would mean building the session sandbox first and would defeat the point of
a cheap early check.

PASS CRITERIA are mechanical, not "reward went up":
  * 10 steps, no OOM
  * sampling/importance_sampling_ratio/mean within [0.9, 1.1]
  * frac_reward_zero_std logged and < 1.0 (some group has spread)
  * a non-trivial fraction of rollouts produce an APPLICABLE patch

    accelerate launch --config_file configs/accel_fsdp2_9b.yaml \\
        scripts/_p1_swe_grpo.py --steps 10
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from pathlib import Path

PATCH_RE = re.compile(r"<patch>(.*?)</patch>", re.S)

SYSTEM = """You are an expert software engineer fixing a bug in a Python repository.

You will be given a bug report and the current contents of the relevant file(s).
Reply with a single unified diff that fixes the bug, wrapped in <patch> tags:

<patch>
diff --git a/path/to/file.py b/path/to/file.py
--- a/path/to/file.py
+++ b/path/to/file.py
@@ -10,7 +10,7 @@
 unchanged context line
-the buggy line
+the fixed line
 unchanged context line
</patch>

Rules:
- Use the exact paths shown. Include at least 3 lines of context per hunk.
- Change only what is needed to fix the reported bug.
- Do not modify tests."""


def build_prompt(row) -> str:
    ctx = json.loads(row["context"])
    body = "\n\n".join(f"### FILE: {p}\n```python\n{c}\n```" for p, c in ctx.items())
    return (f"## Bug report\n{row['problem_statement']}\n\n"
            f"## Current source\n{body}\n\n"
            "Emit the unified diff that fixes this bug inside <patch></patch>.")


def extract_patch(text: str) -> str:
    m = PATCH_RE.search(text or "")
    if m:
        return m.group(1).strip("\n") + "\n"
    # Fall back to a bare fenced diff: format slips should not be scored as
    # "wrong fix" when the diff itself may be correct (same argument as
    # CODE_FALLBACK_CREDIT in train/grpo.py).
    m = re.search(r"```(?:diff|patch)?\n(diff --git .*?)```", text or "", re.S)
    return (m.group(1).strip("\n") + "\n") if m else ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/agentic/swesmith_train_ctx.parquet")
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--prompts-per-step", type=int, default=4)
    ap.add_argument("--max-completion-tokens", type=int, default=3072)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--vllm-gpu-fraction", type=float, default=0.24)
    ap.add_argument("--p2p-cap", type=int, default=40)
    ap.add_argument("--grade-concurrency", type=int, default=16)
    ap.add_argument("--run-id", default="p1_swe")
    args = ap.parse_args()

    import pandas as pd
    import torch
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    # Force disable_custom_all_reduce on TRL's colocated engine. vLLM's custom
    # all-reduce kernel dies here with
    #   Cuda error custom_all_reduce.cuh:455 'invalid argument'
    # at both TP=4 and TP=2, and there is NO VLLM_DISABLE_CUSTOM_ALL_REDUCE env
    # var in vLLM 0.25.1 (checked vllm.envs) -- setting it was a no-op. The knob
    # is a ParallelConfig field reachable only as an LLM(...) kwarg, and TRL
    # constructs the engine itself (trl/generation/vllm_generation.py:351), so a
    # wrapper is the only way to reach it without patching site-packages.
    import vllm as _vllm

    if not getattr(_vllm.LLM, "_rltool_no_custom_ar", False):
        _orig_llm_init = _vllm.LLM.__init__

        def _patched(self, *a, **kw):
            kw.setdefault("disable_custom_all_reduce", True)
            return _orig_llm_init(self, *a, **kw)

        _vllm.LLM.__init__ = _patched
        _vllm.LLM._rltool_no_custom_ar = True

    from rltool.rewards.swe_reward import SweTask, grade_swe_batch

    df = pd.read_parquet(args.data)
    by_prompt: dict[str, dict] = {}
    for r in df.to_dict("records"):
        by_prompt.setdefault(build_prompt(r), r)
    prompts = list(by_prompt)
    print(f"== P1: {len(prompts)} unique prompts from {df.image_name.nunique()} images", flush=True)

    # Conversational prompts so the SYSTEM spec (diff format + rules) actually
    # reaches the model. It was previously defined and never referenced: the model
    # only ever saw "...inside <patch></patch>" with no example, and answered with
    # prose plus a ```patch fence. Measured effect of the omission: 0/8 applicable.
    dataset = Dataset.from_dict({"prompt": [
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}]
        for p in prompts]})

    stats = {"applied": 0, "graded": 0, "solved": 0}

    def swe_reward(completions, prompts=None, **kwargs):  # noqa: A002
        texts = [c if isinstance(c, str) else c[-1]["content"] for c in completions]
        rows = [by_prompt[p[-1]["content"] if isinstance(p, list) else p]
                for p in prompts]
        tasks = [SweTask.from_row(r) for r in rows]
        patches = [extract_patch(t) for t in texts]
        verdicts = asyncio.run(grade_swe_batch(
            tasks, patches, concurrency=args.grade_concurrency,
            p2p_cap=args.p2p_cap, timeout_s=300.0))
        stats["graded"] += len(verdicts)
        stats["applied"] += sum(1 for v in verdicts if v.status != "patch_failed")
        stats["solved"] += sum(1 for v in verdicts if v.reward > 0)
        print(f"   [reward] {sum(1 for v in verdicts if v.reward>0)}/{len(verdicts)} solved, "
              f"{sum(1 for v in verdicts if v.status=='patch_failed')} unapplicable, "
              f"cum_applied={stats['applied']}/{stats['graded']}", flush=True)
        return [v.reward for v in verdicts]

    swe_reward.__name__ = "swe"

    out_dir = f"results/grpo_{args.run_id}"
    cfg = GRPOConfig(
        output_dir=out_dir,
        seed=0,
        num_generations=args.num_generations,
        # P0 measured 16 B/param = 35.1 GiB/GPU on 4 for the fp32-master config;
        # scale_rewards="none" keeps advantages un-normalised (DAPO/Dr.GRPO style).
        beta=0.0,
        temperature=1.0,
        loss_type="dapo",
        scale_rewards="none",
        learning_rate=1e-6,
        per_device_train_batch_size=1,
        # TRL sizes the generation batch as
        #   ptbs * num_processes * gradient_accumulation_steps
        # so accumulation must be divided by world size to land on the intended
        # prompts-per-step. Setting it to prompts*G directly gave 4x too many
        # unique prompts per step (16, not 4) and 4x the container grading load.
        gradient_accumulation_steps=max(
            1, args.prompts_per_step * args.num_generations
            // max(int(os.environ.get("WORLD_SIZE", "1")), 1)),
        max_steps=args.steps,
        warmup_steps=2,
        max_grad_norm=1.0,
        bf16=True,
        # FSDP2 owns activation checkpointing (fsdp_activation_checkpointing: true
        # in configs/accel_fsdp2_9b.yaml). Setting BOTH raises:
        #   "activation_checkpointing in FSDP config and gradient_checkpointing in
        #    training arg can't be set to True simultaneously"
        gradient_checkpointing=False,
        max_completion_length=args.max_completion_tokens,
        vllm_max_model_length=args.max_model_len,
        use_vllm=True,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=args.vllm_gpu_fraction,
        # Colocate puts a FULL 9.41B bf16 copy (17.5 GiB) on every rank alongside
        # the 35.1 GiB of sharded fp32 training state. Without sleep mode the two
        # coexist and vLLM gets no room for KV blocks:
        #   ValueError: No available memory for the cache blocks
        # Sleep mode offloads the engine between generation and the backward pass,
        # so peak is max(generation, training) rather than their sum.
        vllm_enable_sleep_mode=True,
        # TP=4 shards the engine's weights across the 4 GPUs (4.4 GiB/GPU) instead
        # of colocate's default full replica per rank (17.5 GiB/GPU). With the
        # replica, train state 35.1 + activations ~21 + engine 27 = 83 GiB and the
        # backward OOM'd at step 1 on a 79.18 GiB card. num_key_value_heads=4, so
        # TP must divide 4: TP=4 is the largest legal value.
        # TP=2, not 4. All 8 GPUs are NVLink (NV18), but 0-3 and 4-7 sit on
        # DIFFERENT CPU SOCKETS (0-55,112-167 vs 56-111,168-223, SYS between the
        # NIC domains). A TP=4 group over 0,1,6,7 straddles both and vLLM's custom
        # all-reduce dies with
        #   Cuda error custom_all_reduce.cuh:455 'invalid argument'
        # (VLLM_DISABLE_CUSTOM_ALL_REDUCE=1 is ignored by TRL's engine construction).
        # TP=2 forms {0,1} and {6,7} -- each group inside one socket.
        vllm_tensor_parallel_size=2,
        logging_steps=1,
        save_steps=args.steps,
        save_total_limit=1,
        log_completions=True,
        report_to="none",
    )

    trainer = GRPOTrainer(
        model=args.model, reward_funcs=[swe_reward], args=cfg, train_dataset=dataset
    )
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "run_config.json").write_text(json.dumps(vars(args), indent=2))
    trainer.train()
    print(f"== P1 done: solved {stats['solved']}/{stats['graded']}, "
          f"applicable {stats['applied']}/{stats['graded']}", flush=True)

    from rltool.proc import hard_exit

    hard_exit(0)


if __name__ == "__main__":
    main()
