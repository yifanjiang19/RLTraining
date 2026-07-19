"""Keep only training problems the base model can already sometimes solve.

    python -m rltool.data.filter_solvable --source deepscaler --target 900

Why this exists. Measured on run 20260719_091350Z from the saved completions,
fraction of rollouts earning reward > 0 by source:

    kodcode     52.9%      mbpp        48.4%
    gsm8k       24.8%      math        22.9%
    deepscaler   5.3%   <-- competition problems, far above a 1.5B's reach

GRPO's advantage is the spread of rewards *within* a group of G rollouts on one
prompt. At p=0.053 with G=8, P(all 8 fail) = 0.947^8 = 65%, so two thirds of
DeepScaleR groups are generated, executed, graded, and then contribute exactly
zero gradient. DeepScaleR was 24% of the rollouts, so ~16% of total compute was
being spent on groups that cannot teach anything.

The screen: sample the base model `--samples` times per problem at the training
temperature, keep a problem if ANY sample is correct. That selects for p > 0,
which is the only property GRPO actually requires.

Screening runs in CHUNKS and stops the moment the target is met. The first
version batched every screened problem into one generate() call and truncated
afterwards, which at a ~20% keep rate meant generating ~23% more rollouts than
the target needed. Chunking keeps the batching win -- one call per chunk, not one
per problem -- while making early exit possible.

Two honest caveats, both worth reading before using the output:

  * A problem no sample solves may still be learnable -- rejection sampling
    cannot tell "impossible" from "not yet". The filter buys gradient density at
    the cost of the hardest tail.
  * Screening uses LENIENT extraction, which falls back to the last number in the
    text. On problems with large numeric answers a wrong rollout can match by
    coincidence, so the kept set is optimistic. Reported alongside the strict
    count so the gap is visible.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from rltool.data.prepare import read_parquet, write_parquet
from rltool.data.schema import Example


def _dump_chunk(directory, index, batch, replicated, rollouts, strict, lenient,
                samples) -> None:
    """One .txt per chunk: every rollout, grouped by problem, with both verdicts.

    Written per chunk rather than at the end so a job that dies late still leaves
    everything it generated. The kept/dropped decision is shown per problem so a
    reader can check the filter's judgement against the actual text -- which is
    the only way to see whether a LENIENT-only match was a real solve or the
    last-number fallback matching by coincidence.
    """
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"chunk_{index:03d}.txt"
    with open(path, "w", encoding="utf-8") as fh:
        for i, example in enumerate(batch):
            window = slice(i * samples, (i + 1) * samples)
            s_recs, l_recs = strict[window], lenient[window]
            any_s = any(r.correct for r in s_recs)
            any_l = any(r.correct for r in l_recs)
            verdict = "KEPT" if any_l else "DROPPED"
            flag = "  <-- LENIENT-ONLY" if (any_l and not any_s) else ""
            fh.write("=" * 100 + "\n")
            fh.write(f"[{example.task_id}] {verdict}{flag}\n")
            fh.write(f"    strict {sum(r.correct for r in s_recs)}/{samples}   "
                     f"lenient {sum(r.correct for r in l_recs)}/{samples}\n")
            fh.write(f"    GOLD = {example.answer!r}\n")
            fh.write("-" * 100 + "\nQUESTION:\n" + example.question.strip() + "\n")
            for j in range(samples):
                sr, lr = s_recs[j], l_recs[j]
                fh.write("-" * 100 + "\n")
                fh.write(f"SAMPLE {j}  strict={'PASS' if sr.correct else 'FAIL'} "
                         f"lenient={'PASS' if lr.correct else 'FAIL'}  "
                         f"tool_calls={sr.num_tool_calls}\n")
                fh.write(f"    strict extracted  = {sr.extracted!r}\n")
                fh.write(f"    lenient extracted = {lr.extracted!r}\n")
                fh.write(rollouts[i * samples + j].text.strip() + "\n")
            fh.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--data", type=Path, default=Path("data/train.parquet"),
                        help="pool to screen; must already be decontaminated")
    parser.add_argument("--source", required=True,
                        help="only screen examples from this source")
    parser.add_argument("--samples", type=int, default=4,
                        help="rollouts per problem; keep if ANY is correct")
    parser.add_argument("--target", type=int, default=900,
                        help="stop once this many problems are kept")
    parser.add_argument("--screen-limit", type=int, default=None,
                        help="cap on problems screened (default: whole pool)")
    parser.add_argument("--chunk", type=int, default=500,
                        help="problems screened per generate() call. Screening "
                             "stops as soon as --target is reached, so this is "
                             "the granularity of wasted work: the last chunk is "
                             "the only one that can overshoot.")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="match the training temperature, not eval's 0.0 -- "
                             "the screen must reflect the distribution GRPO "
                             "actually samples from")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path,
                        default=Path("data/solvable_deepscaler.parquet"))
    parser.add_argument("--dump-rollouts", type=Path, default=None,
                        help="write every screened rollout to a .txt with its "
                             "strict/lenient verdict. Without this the "
                             "trajectories are discarded, and re-screening under "
                             "a different rule (>=2 of 4, or strict instead of "
                             "lenient) means regenerating everything.")
    parser.add_argument("--gpu-fraction", type=float, default=0.12)
    parser.add_argument("--max-tool-calls", type=int, default=3)
    parser.add_argument("--max-completion-tokens", type=int, default=1024)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--sandbox-uds", default="/run/rltool/exec.sock")
    parser.add_argument("--adaptive-tool", action="store_true", default=True)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    from rltool.eval.harness import EvalHarness
    from rltool.eval.run_eval import load_model
    from rltool.sandbox.client import SandboxClient
    from rltool.tools.loop import shutdown_runner
    from rltool.tools.protocol import get_protocol

    pool = [e for e in read_parquet(args.data) if e.source == args.source]
    random.Random(args.seed).shuffle(pool)
    if args.screen_limit:
        pool = pool[: args.screen_limit]
    print(f"==> screening {len(pool)} {args.source} problems, "
          f"{args.samples} samples each, temperature {args.temperature}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    llm = load_model(args.model, args.seed, args.gpu_fraction, args.max_model_len)
    harness = EvalHarness(
        llm=llm,
        tokenizer=tokenizer,
        protocol=get_protocol("fenced", args.max_tool_calls,
                              adaptive=args.adaptive_tool),
        sandbox=SandboxClient(uds=args.sandbox_uds),
        max_tool_calls=args.max_tool_calls,
        max_completion_tokens=args.max_completion_tokens,
    )

    kept: list[Example] = []
    n_strict = n_lenient = screened = rollouts_run = 0

    # Chunked, so generation stops as soon as the target is met. Within a chunk
    # the prompts are replicated x samples into ONE generate() call -- the engine
    # batches every active rollout together, so `samples` sequential passes would
    # cost far more wall clock for the same rollouts.
    for start in range(0, len(pool), args.chunk):
        if len(kept) >= args.target:
            break
        batch = pool[start : start + args.chunk]
        replicated: list[Example] = []
        for example in batch:
            replicated.extend([example] * args.samples)

        rollouts = harness.rollout(replicated, use_tool=True,
                                   temperature=args.temperature, seed=args.seed)
        strict = harness.grade(replicated, rollouts, lenient=False)
        lenient = harness.grade(replicated, rollouts, lenient=True)
        rollouts_run += len(replicated)
        screened += len(batch)

        for i, example in enumerate(batch):
            window = slice(i * args.samples, (i + 1) * args.samples)
            any_strict = any(r.correct for r in strict[window])
            any_lenient = any(r.correct for r in lenient[window])
            n_strict += any_strict
            n_lenient += any_lenient
            if any_lenient and len(kept) < args.target:
                kept.append(example)

        if args.dump_rollouts:
            _dump_chunk(args.dump_rollouts, start // args.chunk, batch,
                        replicated, rollouts, strict, lenient, args.samples)

        print(f"    screened {screened:5d}  kept {len(kept):4d}/{args.target}  "
              f"({len(kept) / max(screened, 1):.1%} keep rate, "
              f"{rollouts_run} rollouts)", flush=True)

    pool = pool[:screened]  # report rates over what was actually screened
    rate_l = n_lenient / max(len(pool), 1)
    rate_s = n_strict / max(len(pool), 1)
    print(f"\n==> solvable in >=1 of {args.samples} samples")
    print(f"    lenient : {n_lenient:5d} / {len(pool)}  ({rate_l:.1%})  <- filter uses this")
    print(f"    strict  : {n_strict:5d} / {len(pool)}  ({rate_s:.1%})")
    print(f"    gap     : {n_lenient - n_strict} problems kept on a lenient-only match")
    print(f"    kept    : {len(kept)} (target {args.target})")
    print(f"    rollouts: {rollouts_run} generated "
          f"({rollouts_run / max(len(kept), 1):.1f} per kept problem)")

    write_parquet(kept, args.out)
    stats = {
        "model": args.model, "source": args.source, "samples": args.samples,
        "temperature": args.temperature, "seed": args.seed,
        "screened": screened, "rollouts": rollouts_run,
        "solvable_lenient": n_lenient, "solvable_strict": n_strict,
        "kept": len(kept), "chunk": args.chunk,
    }
    args.out.with_suffix(".json").write_text(json.dumps(stats, indent=2))
    print(f"==> wrote {len(kept)} to {args.out}")

    shutdown_runner()


if __name__ == "__main__":
    main()
