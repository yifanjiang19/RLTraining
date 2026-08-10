"""Async RL sampler worker: one GPU, continuous agentic rollout generation.

Runs vLLM at TP=1 on its assigned GPU and never stops: pick a task, run G
multi-turn episodes against real containers, grade the resulting patches, write
the trajectories to the spool, repeat. It reloads policy weights whenever the
trainer publishes a new version.

Three details the trainer depends on and that are easy to get silently wrong:

  * TOKEN IDS, NOT TEXT. The trajectory is assembled from the ids vLLM actually
    produced, appended turn by turn. Re-tokenising the rendered transcript at the
    end would give a sequence that differs from what the model saw (chat template
    joins, whitespace) and the loss would be computed on the wrong tokens.
  * THE MASK. Model-generated ids get mask 1; observation ids spliced in from the
    container get mask 0. Leaving observations unmasked trains the policy to
    predict pytest output -- nothing crashes and the curves look fine
    (PLAN.md risk #1, tests/test_loss_mask.py).
  * SAMPLER LOGPROBS. Kept per token so the trainer can form an importance ratio
    against its own recomputed logprobs. Without them async training is
    uncorrected off-policy.

    CUDA_VISIBLE_DEVICES=0 python scripts/_async_sampler.py --worker 0
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import json
import re
import time
import uuid
from pathlib import Path

BASH_RE = re.compile(r"<bash>(.*?)</bash>", re.S)
THINK_RE = re.compile(r"^.*?</think>", re.S)
DONE_RE = re.compile(r"<done\s*/?>|</done>", re.I)

# WHY THE TOOLS ARE HERE AND NOT ONLY IN THE EVAL HARNESS.
# Every SWE-bench Pro leaderboard row is SWE-agent, and what it gives the model
# that a bash-only scaffold does not is `str_replace_editor` and `filemap`.
# Installing them at EVAL time alone does not help: measured on 5 episodes, the
# base 9B used a tool in 1/5 episodes and 3/83 commands, and all 3 attempts were
# malformed. The leaderboard models use these tools well because they were
# post-trained on that style; ours was not. RL is the lever we have -- so the
# tools have to be present in the ROLLOUTS for the policy to learn them, and the
# training prompt must match the eval prompt or nothing transfers.
SYSTEM = """You are an expert software engineer fixing a bug in a Python repository.

You are in a bash shell at /testbed with the repository checked out and its test
environment active. Work step by step.

Emit exactly ONE shell command per reply, inside <bash> tags:

<bash>
grep -rn "some_function" --include=*.py .
</bash>

One block may hold ONE command, or several chained with && or ||, or a heredoc.
Prefer one compound command over several turns. You will see the command's
combined stdout and stderr, then may issue another command.

Two extra commands are installed for you. PREFER THEM over cat and sed -i.

`filemap FILE` - print a file with long function bodies elided. Use it instead of
`cat` to get oriented in a large file.

`str_replace_editor` - view and edit files safely:
  str_replace_editor view FILE [--view_range START END]   # line-numbered
  str_replace_editor str_replace FILE --old_str 'X' --new_str 'Y'
  str_replace_editor insert FILE --insert_line N --new_str 'text'
  str_replace_editor create FILE --file_text '...'
  str_replace_editor undo_edit FILE
`old_str` must match EXACTLY (whitespace included) and be UNIQUE, or the edit is
refused and nothing changes. For multi-line edits pipe a heredoc:

<bash>
str_replace_editor str_replace /testbed/pkg/mod.py <<'EOF'
<<<<<<< OLD
    if a is b:
=======
    if a == b:
>>>>>>> NEW
EOF
</bash>

Approach:
1. Find and run the failing test (`git ls-files "*test*"` beats `find`).
2. Read the relevant source with filemap / str_replace_editor view.
3. EDIT with str_replace_editor. An episode that ends with no edit scores zero,
   so make your best edit early and refine it with the turns that remain.
4. Re-run the test to confirm the fix.

You have {max_turns} turns. When the bug is fixed and the tests pass, reply
with <done/>.
Do not modify test files. Keep commands short and non-interactive."""


async def episode(llm, tok, sp, mgr, task, max_turns, max_ctx, gen_lock):
    """Run one episode; return (ids, mask, logprobs, patch, turns)."""
    from vllm import SamplingParams

    from rltool.eval.agent_tools import install as install_tools

    sid = await mgr.create(task["image_name"], setup_patch=task["patch"])
    # Install BEFORE the first turn. If this fails the episode still runs -- the
    # prompt mentions the tools but plain shell remains available, so a failed
    # install costs quality, not the rollout.
    await install_tools(mgr, sid)
    msgs = [{"role": "system", "content": SYSTEM.format(max_turns=max_turns)},
            {"role": "user", "content": f"## Bug report\n{task['problem_statement']}\n\n"
                                        "Fix it. Start by reproducing the failure."}]
    prompt_ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
    if hasattr(prompt_ids, "input_ids"):          # transformers 5.x BatchEncoding (L14)
        prompt_ids = prompt_ids["input_ids"]
    prompt_ids = list(prompt_ids)

    ids: list[int] = []
    mask: list[int] = []
    lps: list[float] = []
    turns = 0
    try:
        for turns in range(1, max_turns + 1):
            if len(prompt_ids) + len(ids) > max_ctx - 1024:
                break
            # to_thread: llm.generate is a BLOCKING call. Called directly, it
            # holds the event loop and asyncio.gather degenerates back to serial
            # execution -- the concurrency above would be cosmetic. Off-loading it
            # lets several episodes have requests in flight, which is what allows
            # vLLM's scheduler to batch them into one decode step.
            # SINGLE-THREADED generate, serialised by a lock.
            #
            # vLLM's offline LLM class is NOT thread-safe. Running it under
            # asyncio.to_thread so that concurrent episodes could overlap put three
            # threads inside llm.generate() at once, all blocked in
            #   core_client.get_output -> llm_engine.step
            # racing on the engine's output queue: containers idle, GPU at 0%, no
            # errors, no progress. Verified by py-spy.
            #
            # The lock keeps concurrency where it is actually safe and useful --
            # episodes still overlap, so while one is inside generate the others
            # are running their container commands. What we give up is BATCHED
            # decode across episodes; getting that back needs AsyncLLMEngine or
            # the repo's lockstep batched loop (tools/loop.py), not raw threads.
            async with gen_lock:
                out = llm.generate([{"prompt_token_ids": prompt_ids + ids}], sp,
                                   use_tqdm=False)[0].outputs[0]
            gen = list(out.token_ids)
            glp = []
            for pos, tid in zip(out.logprobs or [], gen):
                e = pos.get(tid) if pos else None
                glp.append(float(e.logprob) if e else 0.0)
            if len(glp) != len(gen):
                glp = [0.0] * len(gen)
            ids += gen
            mask += [1] * len(gen)                 # model tokens: trainable
            lps += glp
            text = out.text
            if DONE_RE.search(text):
                break
            m = BASH_RE.search(THINK_RE.sub("", text) or text)
            if not m:
                obs = "\nNo <bash> command found. Emit one command, or <done/>.\n"
            else:
                r = await mgr.exec(sid, m.group(1).strip(), timeout_s=120)
                body = r.stdout if r.stdout.strip() else "(no output)"
                obs = f"\n<output exit_code={r.exit_code}>\n{body[-3000:]}\n</output>\n"
                if r.timed_out:
                    break
            # The observation must be wrapped in REAL chat-template turn markers.
            # Appending raw text left the transcript with no <|im_end|> closing the
            # assistant turn and no <|im_start|>user / <|im_start|>assistant around
            # the observation, so after turn 1 the model could not tell whose turn
            # it was. Read from an archived rollout, it had begun generating
            # "<output exit_code=0>...</output><|im_end|>" ITSELF -- imitating the
            # environment instead of acting. Every multi-turn episode was degraded
            # from turn 2 onward, invisibly in the metrics.
            obs_text = (f"<|im_end|>\n<|im_start|>user\n{obs}<|im_end|>\n"
                        f"<|im_start|>assistant\n")
            obs_ids = tok(obs_text, add_special_tokens=False).input_ids
            ids += obs_ids
            mask += [0] * len(obs_ids)             # observation + markers: NOT trainable
            lps += [0.0] * len(obs_ids)
        patch = await mgr.diff(sid)
    finally:
        await mgr.close(sid)
    return prompt_ids, ids, mask, lps, patch, turns


async def main_async(args):
    import pandas as pd
    import subprocess
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from rltool.rewards.swe_reward import SweTask, grade_swe_batch
    from rltool.sandbox.session import SessionManager
    from rltool.train.async_rl import Trajectory, TrajectorySpool, WeightBus

    df = pd.read_parquet(args.data)
    have = {l.split("/")[-1] for l in subprocess.run(
        ["podman", "images", "--format", "{{.Repository}}"],
        capture_output=True, text=True).stdout.split() if "swesmith" in l}
    df = df[df.image_name.str.split("/").str[-1].isin(have)]
    tasks = df.to_dict("records")
    print(f"[sampler {args.worker}] {len(tasks)} tasks available", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    llm = LLM(model=args.model, dtype="bfloat16", tensor_parallel_size=1,
              gpu_memory_utilization=args.gpu_fraction, max_model_len=args.max_ctx,
              # enforce_eager=False: CUDA graphs were disabled only so the P0b
              # timing harness could exclude graph capture. In production sampling
              # they are a straight decode speedup.
              enforce_eager=False, disable_log_stats=True,
              max_num_seqs=max(16, args.concurrency * 2),
              additional_config={"gdn_prefill_backend": "triton"})
    sp = SamplingParams(temperature=args.temperature, max_tokens=640, logprobs=0,
                        stop=["</bash>"], include_stop_str_in_output=True)
    mgr = SessionManager()
    gen_lock = asyncio.Lock()      # vLLM offline LLM is not thread/coroutine safe
    spool = TrajectorySpool(args.spool)
    bus = WeightBus(args.weights)

    version = bus.current_version()
    rng = __import__("random").Random(args.worker)
    n_ep = 0
    t0 = time.time()
    while time.time() - t0 < args.max_seconds:
        # pick up new weights if the trainer published any
        v = bus.current_version()
        if v > version and bus.path_for(v).exists():
            try:
                import torch
                sd = torch.load(bus.path_for(v), map_location="cpu", weights_only=True)
                llm.collective_rpc("load_weights", args=([(k, t) for k, t in sd.items()],))
                version = v
                print(f"[sampler {args.worker}] loaded policy v{v}", flush=True)
            except Exception as exc:  # noqa: BLE001 -- never kill the sampler over a sync
                print(f"[sampler {args.worker}] weight load failed: "
                      f"{type(exc).__name__}: {exc}"[:200], flush=True)

        task = rng.choice(tasks)
        gid = uuid.uuid4().hex[:12]
        recs = []
        # Episodes run CONCURRENTLY, `concurrency` at a time. Serially, each
        # sampler decoded ONE sequence at a time, which leaves an H100 at ~30%
        # because single-sequence decode is bandwidth-bound on weights, and the
        # GPU additionally idles through every container command. Overlapping
        # episodes lets vLLM batch their decodes and hides the container waits.
        for base in range(0, args.group_size, args.concurrency):
            n = min(args.concurrency, args.group_size - base)
            results = await asyncio.gather(
                *(episode(llm, tok, sp, mgr, task, args.max_turns, args.max_ctx,
                          gen_lock) for _ in range(n)),
                return_exceptions=True)
            for r in results:
                if isinstance(r, Exception):
                    print(f"[sampler {args.worker}] episode error: "
                          f"{type(r).__name__}: {r}"[:160], flush=True)
                    continue
                recs.append(r)
        if not recs:
            continue
        verdicts = await grade_swe_batch(
            [SweTask.from_row(task)] * len(recs), [r[4] for r in recs],
            concurrency=len(recs), p2p_cap=40, timeout_s=300)
        for (p_ids, ids, mask, lps, _patch, turns), v_ in zip(recs, verdicts):
            spool.put(Trajectory(
                task_id=task["instance_id"], group_id=gid, prompt_ids=p_ids,
                completion_ids=ids, mask=mask, logprobs=lps, reward=v_.reward,
                policy_version=version, turns=turns,
                meta={"status": v_.status, "worker": args.worker}))
        n_ep += len(recs)
        solved = sum(1 for v_ in verdicts if v_.reward > 0)
        print(f"[sampler {args.worker}] {task['instance_id'][:38]:38s} "
              f"{solved}/{len(recs)} solved | eps={n_ep} depth={spool.depth()} "
              f"v={version} ({time.time()-t0:.0f}s)", flush=True)

    await mgr.close_all()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    # The FULL train split, not swesmith_train_ctx.parquet. The _ctx file exists
    # only for P1's single-turn setting, where the file bodies had to be extracted
    # into the prompt ahead of time -- that capped it at 183 tasks / 34 images.
    # A multi-turn agent discovers files with the shell, so it needs no context
    # column and can use the whole corpus: 11,605 usable tasks / 37 pulled images.
    # Training an RL policy on 183 tasks would mostly measure memorisation.
    ap.add_argument("--data", default="data/agentic/swesmith_train.parquet")
    ap.add_argument("--spool", default="results/async/spool")
    ap.add_argument("--weights", default="results/async/weights")
    ap.add_argument("--group-size", type=int, default=16)
    ap.add_argument("--concurrency", type=int, default=3,
                    help="episodes in parallel PER SAMPLER. Bounded by rootless "
                         "podman, not by the GPU: at 8 x 5 samplers = 40 "
                         "simultaneous containers, every one wedged in 'Stopping' "
                         "with 40 queued `podman rm -f` and host load 230, while "
                         "the GPUs sat at 0%. Container lifecycle -- not decode -- "
                         "is the scaling limit here. 3 x 5 = 15 is sustainable.")
    ap.add_argument("--max-turns", type=int, default=12)
    ap.add_argument("--max-ctx", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--gpu-fraction", type=float, default=0.80)
    ap.add_argument("--max-seconds", type=float, default=36000)
    args = ap.parse_args()
    asyncio.run(main_async(args))
    from rltool.proc import hard_exit
    hard_exit(0)


if __name__ == "__main__":
    main()
