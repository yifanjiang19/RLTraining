"""Run our policy on SWE-bench Pro or Terminal-Bench 2 and score it officially.

    python scripts/eval_agentic.py --bench swebp --model Qwen/Qwen3.5-9B --tasks 150
    python scripts/eval_agentic.py --bench tb2   --model results/ckpt/v12_hf  --tasks 89

SCAFFOLD. Both benchmarks' own scaffolds are off-distribution for this policy:
SWE-bench Pro's leaderboard default is SWE-agent with native function calling and
a str_replace_editor tool, and Terminal-Bench's Terminus-2 is a JSON protocol
over raw tmux panes with a two-turn completion handshake. A policy RL'd on
<bash> tags scores ~0 on either for parse reasons alone, which measures the
adapter and not the model. We therefore use a bash-only text scaffold -- the
same shape as mini-swe-agent, which IS an official SWE-bench Pro scaffold
(scaleapi/mini-swe-agent:enable-swebp) -- and keep the official INSTANCE
TEMPLATE verbatim. Numbers are comparable to mini-swe-agent-style runs, NOT to
the function-calling leaderboard rows. Say so when reporting.

TURN BUDGET. Official SWE-bench Pro budgets are 250 turns (leaderboard config)
and Terminal-Bench is bounded by a 900 s wall clock rather than turns. Training
ran at 12 turns and 91% of episodes hit that cap, so evaluating at 12 would
measure the cap. Default here is 40, and it is reported alongside every number.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import time
from pathlib import Path

BASH_RE = re.compile(r"<bash>(.*?)</bash>", re.S)
THINK_RE = re.compile(r"^.*?</think>", re.S)
DONE_RE = re.compile(r"<done\s*/?>|</done>", re.I)

# Bash-only scaffold. The "one command, or commands chained with && or ||" line
# and the output-narrowing guidance are verbatim-equivalent to mini-swe-agent's
# official swebp config; at a 40-turn budget the chaining licence matters.
SYSTEM = """You are a helpful assistant that can interact with a computer shell to solve programming tasks.

Emit exactly ONE bash code block per reply, inside <bash> tags:

<bash>
grep -rn "some_function" --include=*.py .
</bash>

One block may contain ONE command, or several commands chained with && or ||, or
a heredoc. Prefer one compound command over several turns.

You will then see the command's combined stdout and stderr:

<output exit_code=0>
...output, truncated in the middle if long...
</output>

Rules:
- Keep reasoning brief; your reply is cut off after {max_tokens} tokens, and a reply
  that never closes </bash> runs nothing and wastes a turn.
- Narrow wide output yourself: `| tail -40`, `| head -40`, `grep -n`, `sed -n '80,140p'`.
- The shell is persistent: your working directory and variables survive between turns.
- Do not run interactive programs, pagers, or editors. Nothing that waits for input.
- You have {max_turns} turns. When the task is complete, reply <done/> with no command.

Two extra commands are installed for you. PREFER THEM over cat/sed -i.

`filemap FILE` - read a file with long function bodies elided. Use this instead of
`cat` to find your way around a large file; then `str_replace_editor view` the part
you care about.

`str_replace_editor` - view and edit files safely:
  str_replace_editor view FILE [--view_range START END]   # line-numbered
  str_replace_editor view DIR                             # list files, 2 levels
  str_replace_editor str_replace FILE --old_str 'X' --new_str 'Y'
  str_replace_editor insert FILE --insert_line N --new_str 'text'
  str_replace_editor create FILE --file_text '...'
  str_replace_editor undo_edit FILE
`old_str` must match the file EXACTLY (whitespace included) and must be UNIQUE;
if it is not unique the edit is refused and nothing changes, so include enough
surrounding context. For multi-line edits pipe a heredoc instead of quoting:

<bash>
str_replace_editor str_replace /app/pkg/mod.py <<'EOF'
<<<<<<< OLD
    if a is b:
        return None
=======
    if a == b:
        return None
>>>>>>> NEW
EOF
</bash>

Work in this order: locate the failing test, read the relevant source with
filemap/view, EDIT with str_replace_editor, then re-run the test. An episode that
ends without an edit scores zero, so make your best edit early and refine it.
"""


async def episode(llm, tok, sp, mgr, sid, task_prompt, max_turns, max_ctx, gen_lock,
                  max_tokens, tools=True, proto=None):
    """Run one agentic episode in an existing session. Returns (turns, transcript).

    All model-facing format lives behind `proto` (see eval/protocols.py), so a
    model with its own tool channel and a model driven by <bash> tags run through
    identical harness logic and are scored the same way.
    """
    from rltool.eval.protocols import BashTagProtocol
    # Only advertise the editor/filemap when they were actually installed, so
    # --no-tools is a clean A/B and never promises a command that is not there.
    sys_txt = SYSTEM if tools else SYSTEM.split("Two extra commands")[0]
    sys_txt = sys_txt.format(max_turns=max_turns, max_tokens=max_tokens)
    proto = proto or BashTagProtocol(sys_txt)
    msgs = proto.initial_messages(task_prompt)
    turns = 0
    for turns in range(1, max_turns + 1):
        text = proto.render(tok, msgs)
        if len(tok(text).input_ids) > max_ctx - (max_tokens + 512):
            break
        async with gen_lock:                      # vLLM offline LLM is not thread-safe
            out = llm.generate([text], sp, use_tqdm=False)[0].outputs[0].text
        parsed = proto.parse(out)
        proto.append_action(msgs, out, parsed)
        kind, cmd = parsed
        if kind == "done":
            break
        if kind == "noop":
            proto.append_format_error(msgs)
            continue
        r = await mgr.exec(sid, cmd, timeout_s=300)
        body = r.stdout if r.stdout.strip() else "(no output)"
        if len(body) > 6000:                      # head+tail, never silent tail-only
            body = (body[:3000] + f"\n[... {len(body)-6000} characters elided; rerun "
                    f"with head/tail/grep/sed for a narrower slice ...]\n" + body[-3000:])
        proto.append_observation(msgs, body, r.exit_code)
        if r.timed_out:
            break
    return turns, msgs


async def one_swebp(llm, tok, sp, task, args, gen_lock, save_dir):
    from rltool.eval.agent_tools import install as install_tools
    from rltool.eval.swebench_pro import (REPO_DIR, build_task_prompt, grade)
    from rltool.sandbox.session import SessionManager
    mgr = SessionManager(cpus="4", memory="8g", network=False, workdir=REPO_DIR,
                         preamble="", clear_entrypoint=True)
    sid = None
    try:
        sid = await mgr.create(task.image, start_timeout_s=600)
        if args.tools:
            await install_tools(mgr, sid)
        setup = await mgr.exec(sid, task.before_repo_set_cmd, timeout_s=600)
        if setup.exit_code not in (0, None):
            return {"instance_id": task.instance_id, "reward": 0.0,
                    "status": "setup_failed", "turns": 0,
                    "detail": setup.stdout[-300:]}
        turns, msgs = await episode(llm, tok, sp, mgr, sid, build_task_prompt(task),
                                    args.max_turns, args.max_ctx, gen_lock,
                                    args.max_tokens, args.tools, args.proto)
        diff = await mgr.diff(sid)
    except Exception as exc:                                       # noqa: BLE001
        return {"instance_id": task.instance_id, "reward": 0.0, "status": "error",
                "turns": 0, "detail": f"{type(exc).__name__}: {exc}"[:300]}
    finally:
        if sid:
            await mgr.close(sid)
    v = await grade(task, diff)
    rec = {"instance_id": task.instance_id, "repo": task.repo, "language": task.language,
           "reward": v.reward, "status": v.status, "turns": turns,
           "f2p": f"{v.f2p_passed}/{v.f2p_total}", "p2p": f"{v.p2p_passed}/{v.p2p_total}",
           "diff_bytes": len(diff), "detail": v.detail[:200]}
    if save_dir:
        _save(save_dir, f"{'solved' if v.reward > 0 else 'failed'}__{task.instance_id[:70]}",
              {**rec, "patch": diff, "transcript": msgs})
    return rec


async def one_tb2(llm, tok, sp, task, args, gen_lock, save_dir):
    from rltool.eval.agent_tools import install as install_tools
    from rltool.eval.terminal_bench import (WORKDIR, build_task_prompt,
                                            grade_in_container)
    from rltool.sandbox.session import SessionManager
    # network=True: the official verifier apt-gets curl and fetches uv, and the
    # tasks start from an empty /app and legitimately install packages.
    mgr = SessionManager(cpus="4", memory="8g", network=True, workdir=WORKDIR,
                         preamble="", clear_entrypoint=True)
    sid = None
    try:
        sid = await mgr.create(task.image, start_timeout_s=600)
        if args.tools:
            await install_tools(mgr, sid)
        turns, msgs = await episode(llm, tok, sp, mgr, sid, build_task_prompt(task),
                                    args.max_turns, args.max_ctx, gen_lock,
                                    args.max_tokens, args.tools, args.proto)
        v = await grade_in_container(mgr._sessions[sid].container, task)
    except Exception as exc:                                       # noqa: BLE001
        return {"task_name": task.task_name, "reward": 0.0, "status": "error",
                "turns": 0, "detail": f"{type(exc).__name__}: {exc}"[:300]}
    finally:
        if sid:
            await mgr.close(sid)
    rec = {"task_name": task.task_name, "category": task.category,
           "difficulty": task.difficulty, "reward": v.reward, "status": v.status,
           "turns": turns, "detail": v.detail[:200]}
    if save_dir:
        _save(save_dir, f"{'solved' if v.reward > 0 else 'failed'}__{task.task_name[:70]}",
              {**rec, "transcript": msgs})
    return rec


def _save(save_dir, name, payload):
    os.makedirs(save_dir, exist_ok=True)
    Path(save_dir, f"{name}.json").write_text(json.dumps(payload, indent=1))


async def _drive(llm, tok, sp, tasks, args, gen_lock, sem, runner):
    """Backend-agnostic episode driver.

    Both the vLLM and the transformers backend go through here, so the two are
    scored by byte-identical harness logic and any score difference is the model,
    not the plumbing.
    """
    rows, t0, done = [], time.time(), 0

    async def work(t):
        nonlocal done
        async with sem:
            r = await runner(llm, tok, sp, t, args, gen_lock, args.save_dir)
        rows.append(r)
        done += 1
        name = r.get("instance_id") or r.get("task_name")
        print(f"  [{done}/{len(tasks)}] {str(name)[:52]:52s} "
              f"r={r['reward']:.0f} {r['status']:14s} turns={r['turns']:2d} "
              f"({time.time()-t0:.0f}s)", flush=True)
        Path(args.out).write_text(json.dumps(rows, indent=1))

    await asyncio.gather(*(work(t) for t in tasks), return_exceptions=True)

    n = len(rows) or 1
    soln = sum(1 for r in rows if r["reward"] > 0)
    print(f"\n== {args.bench} RESULT  model={args.model}  backend={args.backend} ==")
    print(f"  resolved {soln}/{len(rows)} = {100*soln/n:.1f}%   (max_turns={args.max_turns})")
    from collections import Counter
    print("  status:", dict(Counter(r["status"] for r in rows)))
    key = "language" if args.bench == "swebp" else "difficulty"
    if rows and key in rows[0]:
        for k in sorted({r.get(key, "?") for r in rows}):
            g = [r for r in rows if r.get(key, "?") == k]
            print(f"    {str(k):10s} {sum(1 for r in g if r['reward']>0):3d}/{len(g):3d} "
                  f"= {100*sum(1 for r in g if r['reward']>0)/len(g):5.1f}%")
    Path(args.out).write_text(json.dumps(rows, indent=1))
    print(f"  wrote {args.out}")


async def main_async(args):
    import pandas as pd
    from transformers import AutoTokenizer

    if args.bench == "swebp":
        from rltool.eval.swebench_pro import SwebpTask
        df = pd.read_parquet(args.data or "data/bench/swebench_pro_subset.parquet")
        tasks = [SwebpTask.from_row(r) for _, r in df.iterrows()]
        tasks = [t for t in tasks if t.has_scripts()]
        runner = one_swebp
    else:
        from rltool.eval.terminal_bench import TbTask
        df = pd.read_parquet(args.data or "data/bench/terminal_bench_2.parquet")
        tasks = [TbTask.from_row(r) for _, r in df.iterrows()]
        runner = one_tb2

    # Only tasks whose image is local: a mid-run pull would stall the GPU.
    import subprocess
    have = subprocess.run(["podman", "images", "--format", "{{.Repository}}:{{.Tag}}"],
                          capture_output=True, text=True).stdout
    def _local(t):
        img = t.image if "/" in t.image else f"docker.io/{t.image}"
        return (img in have) or (f"docker.io/{t.image}" in have)
    n_all = len(tasks)
    tasks = [t for t in tasks if _local(t)]
    print(f"== {args.bench}: {len(tasks)}/{n_all} tasks with local images", flush=True)
    # Shard by [offset : offset+tasks] so a run already in flight can be EXTENDED
    # by launching complementary slices on other GPUs, instead of restarting it.
    # The task list is deterministic (fixed-seed subset + stable local-image
    # filter), so slices from different processes do not overlap and their JSON
    # outputs merge cleanly.
    if args.offset:
        tasks = tasks[args.offset:]
    if args.tasks:
        tasks = tasks[: args.tasks]
    print(f"   slice [{args.offset}:{args.offset + len(tasks)}] -> {len(tasks)} tasks",
          flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    # Pick the action protocol from the model's own chat template. A model with a
    # native tool channel (Muse-Glimmer: <atem:function_calls>) must not be forced
    # into our <bash> prose format -- measured, that produced 8/8 parseable turns
    # of `ls`/`pwd`/`echo hi` and a 16-byte diff, i.e. a score for our adapter.
    from rltool.eval.protocols import pick as pick_proto
    _sys = (SYSTEM if args.tools else SYSTEM.split("Two extra commands")[0])
    args.proto = pick_proto(tok, _sys.format(max_turns=args.max_turns,
                                             max_tokens=args.max_tokens),
                            forced=args.protocol)
    print(f"   protocol: {args.proto.name} (tools_arg={args.proto.uses_tools_arg})",
          flush=True)
    if args.backend == "hf":
        # For checkpoints no released vLLM can serve (e.g. Muse-Glimmer-30B,
        # MuseGlimmerForConditionalGeneration -- absent from vllm 0.25.1's 356
        # archs and from vllm main; support is an unmerged PR). Same harness,
        # same prompts, ~10x slower.
        from rltool.eval.hf_backend import HFRunner

        class _SP:                      # SamplingParams stand-in, no vllm import
            def __init__(self, **kw): self.__dict__.update(kw)
        # Cap per-GPU usage explicitly. With device_map="auto" alone, accelerate
        # sized the shards from free memory at load time, then a neighbour grew
        # and generation OOM'd ("GPU 1 ... 17.44 MiB is free"); it had also
        # silently offloaded layers to CPU ("parameters are on the meta device").
        mm = None
        if args.gpu_mem_gib:
            import torch
            mm = {i: f"{args.gpu_mem_gib}GiB" for i in range(torch.cuda.device_count())}
            mm["cpu"] = "0GiB"          # refuse CPU offload: it is silently ~100x slower
        llm = HFRunner(args.model, max_ctx=args.max_ctx, device_map=args.device_map,
                       max_memory=mm)
        sp = _SP(temperature=args.temperature, top_p=args.top_p,
                 max_tokens=args.max_tokens, stop=args.proto.stop)
        gen_lock = asyncio.Lock()
        sem = asyncio.Semaphore(args.concurrency)
        return await _drive(llm, tok, sp, tasks, args, gen_lock, sem, runner)
    # gpu_memory_utilization is a fraction of TOTAL device memory and counts
    # memory already held by OTHER processes against our budget. This box shares
    # GPUs with another user's job, so passing a fraction sized to our own needs
    # (0.42) left vLLM with a target BELOW current usage and it died with
    # "No available memory for the cache blocks". --gpu-fraction is therefore
    # computed from live free memory at launch, not guessed.
    from vllm import LLM, SamplingParams          # only on the vLLM path
    llm = LLM(model=args.model, dtype="bfloat16", tensor_parallel_size=args.tp,
              gpu_memory_utilization=args.gpu_fraction, max_model_len=args.max_ctx,
              disable_log_stats=True, max_num_seqs=args.max_num_seqs,
              enforce_eager=args.enforce_eager, swap_space=2,
              additional_config={"gdn_prefill_backend": "triton"})
    sp = SamplingParams(temperature=args.temperature, top_p=args.top_p,
                        max_tokens=args.max_tokens,
                        stop=args.proto.stop, include_stop_str_in_output=True)
    gen_lock = asyncio.Lock()
    sem = asyncio.Semaphore(args.concurrency)

    return await _drive(llm, tok, sp, tasks, args, gen_lock, sem, runner)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=["swebp", "tb2"], required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--data", default="")
    ap.add_argument("--tasks", type=int, default=0, help="0 = all")
    ap.add_argument("--offset", type=int, default=0,
                    help="start at this index; lets extra GPUs extend a running run")
    ap.add_argument("--max-turns", type=int, default=40)
    ap.add_argument("--max-ctx", type=int, default=32768)
    # 2048 not 1024: 58% of replies with no parsable <bash> were token-cap
    # truncation (27% opened <bash> and never closed it).
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--no-tools", dest="tools", action="store_false",
                    help="disable str_replace_editor/filemap (A/B baseline)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--protocol", choices=["auto", "bash", "atem"], default="auto",
                    help="action format; auto sniffs the model's chat template")
    ap.add_argument("--backend", choices=["vllm", "hf"], default="vllm",
                    help="hf = transformers .generate(); for archs vLLM cannot load")
    ap.add_argument("--gpu-mem-gib", type=int, default=0,
                    help="hf backend: hard cap per visible GPU; 0 = let accelerate decide")
    ap.add_argument("--device-map", default="auto",
                    help="hf backend only; 'auto' shards across visible GPUs")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--gpu-fraction", type=float, default=0.45)
    ap.add_argument("--max-num-seqs", type=int, default=8)
    ap.add_argument("--enforce-eager", action="store_true",
                    help="skip CUDA graph capture; saves a few GiB under memory pressure")
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--save-dir", default="")
    ap.add_argument("--out", default="results/eval_agentic.json")
    args = ap.parse_args()
    asyncio.run(main_async(args))
    from rltool.proc import hard_exit
    hard_exit(0)


if __name__ == "__main__":
    main()
