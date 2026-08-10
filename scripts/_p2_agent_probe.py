"""P2: does a MULTI-TURN shell agent produce usable reward variance?

P1 answered the single-turn version and the answer was no: asked for one exact
unified diff, Qwen3.5-9B left `frac_reward_zero_std` at 1.0 on most steps -- every
rollout in a group scored 0, so GRPO had no gradient. The hypothesis is that the
missing ingredient is not model capability but FEEDBACK: an agent that can run the
failing test, read the traceback, and edit again is solving a much easier problem
than one that must emit a correct patch blind.

This measures that directly, with no trainer involved.

The gate (PLAN.md's zero-gradient argument, applied at 9B):
    >= 25% of task groups must land STRICTLY between 0 and 1 at G=k.
A group at 0/k or k/k contributes exactly zero advantage, so the fraction in
between is the fraction of compute that can produce a gradient at all.

Reward uses PATCH TRANSFER, not the agent's own container: the diff is replayed
into a FRESH container and graded there. Grading the live container would let a
rollout pass by editing conftest.py, installing a sitecustomize.py, or stubbing a
module -- none of which restoring the test files would undo.

    python scripts/_p2_agent_probe.py --tasks 20 --samples 4 --max-turns 20
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time

BASH_RE = re.compile(r"<bash>(.*?)</bash>", re.S)
# Qwen3.5 emits chain-of-thought; a stray "</think>" leaked into transcripts and
# anything before it is reasoning, not a command. Strip it before parsing.
THINK_RE = re.compile(r"^.*?</think>", re.S)
DONE_RE = re.compile(r"<done\s*/?>|</done>", re.I)

SYSTEM = """You are an expert software engineer fixing a bug in a Python repository.

You are in a bash shell at /testbed with the repository checked out and its test
environment active. Work step by step.

Emit exactly ONE shell command per reply, inside <bash> tags:

<bash>
grep -rn "some_function" --include=*.py .
</bash>

You will see the command's output, then may issue another command.

Suggested approach:
1. Find and run the failing test (`git ls-files "*test*"` is faster than `find`;
   ignore docs/ and examples/).
2. Read the relevant source with grep/sed/cat.
3. Edit the file (python - <<'EOF' ... EOF, or sed -i).
4. Re-run the test to confirm the fix.

When the bug is fixed and the tests pass, reply with <done/>.
Do not modify test files. Keep commands short and non-interactive."""


async def run_episode(llm, tok, sp_cls, mgr, task, max_turns, max_ctx):
    """One agentic episode. Returns (solved_patch, n_turns, transcript)."""
    from rltool.sandbox.session import SessionManager  # noqa: F401

    sid = await mgr.create(task["image_name"], setup_patch=task["patch"])
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content":
             f"## Bug report\n{task['problem_statement']}\n\n"
             f"Fix it. Start by reproducing the failure."}]
    turns = 0
    try:
        for turns in range(1, max_turns + 1):
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            if len(tok(text).input_ids) > max_ctx - 1024:
                break                                    # context budget spent
            out = llm.generate([text], sp_cls, use_tqdm=False)[0].outputs[0].text
            msgs.append({"role": "assistant", "content": out})
            if DONE_RE.search(out):
                break
            m = BASH_RE.search(THINK_RE.sub("", out) or out)
            if not m:
                msgs.append({"role": "user", "content":
                             "No <bash> command found. Emit one command in <bash></bash>, "
                             "or <done/> if finished."})
                continue
            r = await mgr.exec(sid, m.group(1).strip(), timeout_s=120)
            body = r.stdout if r.stdout.strip() else "(no output)"
            msgs.append({"role": "user", "content":
                         f"<output exit_code={r.exit_code}>\n{body[-4000:]}\n</output>"})
            if r.timed_out:
                break                                    # session desynchronised
        patch = await mgr.diff(sid)
    finally:
        await mgr.close(sid)
    return patch, turns, msgs


async def main_async(args):
    import pandas as pd
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from rltool.rewards.swe_reward import SweTask, grade_swe_batch
    from rltool.sandbox.session import SessionManager

    df = pd.read_parquet(args.data)
    import subprocess
    have = {l.split("/")[-1] for l in subprocess.run(
        ["podman", "images", "--format", "{{.Repository}}"],
        capture_output=True, text=True).stdout.split() if "swesmith" in l}
    df = df[df.image_name.str.split("/").str[-1].isin(have)]
    # one task per image where possible: variance across repos, not within one
    df = df.groupby("image_name", group_keys=False).head(2).head(args.tasks)
    tasks = df.to_dict("records")
    if args.num_shards > 1:
        tasks = tasks[args.shard::args.num_shards]
    print(f"== P2 shard {args.shard}/{args.num_shards}: {len(tasks)} tasks x "
          f"{args.samples} samples, <={args.max_turns} turns", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    llm = LLM(model=args.model, dtype="bfloat16", tensor_parallel_size=args.tp,
              gpu_memory_utilization=args.gpu_fraction, max_model_len=args.max_ctx,
              enforce_eager=True, disable_log_stats=True, max_num_seqs=16,
              additional_config={"gdn_prefill_backend": "triton"})
    sp = SamplingParams(temperature=args.temperature, max_tokens=768,
                        stop=["</bash>"], include_stop_str_in_output=True)
    mgr = SessionManager()

    rows = []
    t0 = time.time()
    for ti, task in enumerate(tasks, 1):
        patches, turn_counts, transcripts = [], [], []
        for _ in range(args.samples):
            try:
                p, n, _msgs = await run_episode(llm, tok, sp, mgr, task,
                                                args.max_turns, args.max_ctx)
                transcripts.append(_msgs)
            except Exception as exc:  # noqa: BLE001
                p, n = "", 0
                transcripts.append([])
                print(f"    episode error: {type(exc).__name__}: {exc}"[:160], flush=True)
            patches.append(p)
            turn_counts.append(n)
        verdicts = await grade_swe_batch(
            [SweTask.from_row(task)] * args.samples, patches,
            concurrency=args.samples, p2p_cap=40, timeout_s=300)
        if args.save_dir:
            import os as _os
            _os.makedirs(args.save_dir, exist_ok=True)
            for k, (msgs_k, v_k) in enumerate(zip(transcripts, verdicts)):
                tag = "solved" if v_k.reward > 0 else "failed"
                fn = f"{args.save_dir}/{tag}__{task['instance_id'][:60]}__s{k}.json"
                json.dump({"instance_id": task["instance_id"],
                           "image": task["image_name"],
                           "reward": v_k.reward, "status": v_k.status,
                           "turns": turn_counts[k],
                           "problem_statement": task["problem_statement"],
                           "patch_submitted": patches[k],
                           "transcript": msgs_k}, open(fn, "w"), indent=1)
        solved = sum(1 for v in verdicts if v.reward > 0)
        rows.append({"instance_id": task["instance_id"], "solved": solved,
                     "n": args.samples, "turns": turn_counts,
                     "applied": sum(1 for v in verdicts if v.status != "patch_failed")})
        print(f"  [{ti}/{len(tasks)}] {task['instance_id'][:44]:44s} "
              f"solved {solved}/{args.samples}  turns={turn_counts}  "
              f"({time.time()-t0:.0f}s)", flush=True)

    await mgr.close_all()

    n_mid = sum(1 for r in rows if 0 < r["solved"] < r["n"])
    n_all = sum(1 for r in rows if r["solved"] == r["n"])
    n_zero = sum(1 for r in rows if r["solved"] == 0)
    pass1 = sum(r["solved"] for r in rows) / max(sum(r["n"] for r in rows), 1)
    frac_mid = n_mid / max(len(rows), 1)
    print("\n== P2 RESULT ==")
    print(f"  mean pass@1        : {pass1:.1%}")
    print(f"  pass@{args.samples} (any solved) : "
          f"{sum(1 for r in rows if r['solved']>0)/max(len(rows),1):.1%}")
    print(f"  groups all-zero    : {n_zero}/{len(rows)}")
    print(f"  groups all-solved  : {n_all}/{len(rows)}")
    print(f"  groups 0<p<1       : {n_mid}/{len(rows)} = {frac_mid:.1%}  "
          f"<- the ONLY ones that give GRPO a gradient")
    print(f"  GATE (>=25%)       : {'PASS' if frac_mid >= 0.25 else 'FAIL'}")
    json.dump({"rows": rows, "frac_gradient_bearing": frac_mid,
               "mean_pass_at_1": pass1}, open(args.out, "w"), indent=2)
    print(f"  wrote {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/agentic/swesmith_train.parquet")
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--tasks", type=int, default=20)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=20)
    ap.add_argument("--max-ctx", type=int, default=24576)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--gpu-fraction", type=float, default=0.85)
    ap.add_argument("--save-dir", default="", help="write every episode transcript here")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--out", default="results/p2_agent_probe.json")
    args = ap.parse_args()
    asyncio.run(main_async(args))
    from rltool.proc import hard_exit
    hard_exit(0)


if __name__ == "__main__":
    main()
