"""P0b: does vLLM reuse the prefix across agentic turns for a hybrid GDN model?

This is the highest-leverage unknown in the whole project. An agentic rollout
resubmits a GROWING conversation every turn. If the prefix is reused, turn N only
prefills the ~few hundred new observation tokens and a step costs seconds of
prefill. If it is not -- which is the real risk here, because 24 of this model's
32 layers are Gated-DeltaNet recurrent layers whose state is not a KV cache and
historically was NOT prefix-cacheable -- every turn re-prefills the entire prefix
and prefill alone dominates the step.

Published estimates for the sibling 27B put the gap at ~35x (17 s vs 559 s of
prefill per step). That is the difference between a 1-day and a 13-day run, so it
is measured before any environment code is written.

METHOD: simulate the agentic pattern directly rather than inferring from flags.
Issue T sequential generate() calls where call N's prompt is call N-1's prompt
plus the text it produced plus a synthetic observation. Time each call.

  * latency FLAT in turn index      -> prefix reused, incremental prefill
  * latency GROWING with turn index -> full re-prefill every turn

Run twice, with and without prefix caching, so the comparison is internal and
does not depend on absolute hardware assumptions.

    python scripts/_p0b_prefill.py --turns 8 --base-tokens 8000
"""

from __future__ import annotations

import argparse
import json
import os
import time


def run(enable_prefix_caching: bool, args, tokenizer) -> list[dict]:
    from vllm import LLM, SamplingParams

    kw = dict(
        model=args.model,
        dtype="bfloat16",
        tensor_parallel_size=args.tp,
        gpu_memory_utilization=args.gpu_fraction,
        max_model_len=args.max_model_len,
        enable_prefix_caching=enable_prefix_caching,
        max_num_seqs=args.max_num_seqs,   # GDN recurrent state is per-SEQUENCE and
                                          # length-independent; left unset vLLM
                                          # over-reserves for it.
        enforce_eager=True,               # exclude CUDA-graph capture from timings
        disable_log_stats=True,
        # FlashInfer's GDN prefill kernel is JIT-compiled on first use and was
        # measured stalling >8 min at TP=4 here. Triton skips the JIT. The backend
        # changes absolute latency but not the question being asked, which is
        # whether the PREFIX is reused across turns.
        additional_config={"gdn_prefill_backend": args.gdn_backend},
    )
    try:
        llm = LLM(**kw)
    except TypeError as exc:
        print(f"  (retrying without max_num_seqs: {exc})")
        kw.pop("max_num_seqs")
        llm = LLM(**kw)

    # A long, non-repetitive base prompt so the prefix is real work to prefill.
    # Build it to an exact TOKEN count: a word like "tok123456" is ~5 tokens, so
    # sizing by word count overshot 4x and the first prompt blew the context limit.
    import random

    rng = random.Random(0)

    def text_of_tokens(n: int) -> str:
        words, ntok = [], 0
        while ntok < n:
            chunk = [f"tok{rng.randrange(10**6)}" for _ in range(max(8, (n - ntok) // 5))]
            words += chunk
            ntok = len(tokenizer(" ".join(words)).input_ids)
        ids = tokenizer(" ".join(words)).input_ids[:n]
        return tokenizer.decode(ids)

    prompt = "You are debugging a repository. Context:\n" + text_of_tokens(args.base_tokens) + "\n"

    params = SamplingParams(temperature=0.0, max_tokens=args.gen_tokens)
    rows = []
    for turn in range(args.turns):
        n_prompt = len(tokenizer(prompt).input_ids)
        t0 = time.time()
        out = llm.generate([prompt], params, use_tqdm=False)
        dt = time.time() - t0
        text = out[0].outputs[0].text
        rows.append({"turn": turn, "prompt_tokens": n_prompt, "sec": round(dt, 3)})
        print(f"    turn {turn}: prompt={n_prompt:>7} tok  {dt:6.2f}s", flush=True)
        # grow the conversation the way an agent would
        prompt = (prompt + text + f"\n<result>observation {turn} "
                  + text_of_tokens(args.obs_tokens) + "</result>\n")
    del llm
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--turns", type=int, default=8)
    ap.add_argument("--base-tokens", type=int, default=8000)
    ap.add_argument("--obs-tokens", type=int, default=300)
    ap.add_argument("--gen-tokens", type=int, default=200)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--gpu-fraction", type=float, default=0.60)
    ap.add_argument("--max-model-len", type=int, default=40960)
    ap.add_argument("--max-num-seqs", type=int, default=32)
    ap.add_argument("--gdn-backend", default="triton",
                    choices=["triton", "flashinfer", "cutedsl"])
    ap.add_argument("--out", default="results/p0b_prefill.json")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)

    result = {"model": args.model, "turns": args.turns, "tp": args.tp}
    for flag in (True, False):
        name = "prefix_cache_on" if flag else "prefix_cache_off"
        print(f"\n== {name} ==", flush=True)
        try:
            result[name] = run(flag, args, tok)
        except Exception as exc:  # noqa: BLE001
            print(f"  FAILED: {type(exc).__name__}: {exc}"[:400], flush=True)
            result[name] = {"error": f"{type(exc).__name__}: {exc}"[:400]}

    on, off = result.get("prefix_cache_on"), result.get("prefix_cache_off")
    if isinstance(on, list) and len(on) >= 2:
        first, last = on[0]["sec"], on[-1]["sec"]
        growth = last / max(first, 1e-9)
        # Prompt grew by this factor over the run; latency growing in step with it
        # means no reuse, latency flat means the prefix was cached.
        ptok_growth = on[-1]["prompt_tokens"] / max(on[0]["prompt_tokens"], 1)
        result["verdict"] = (
            f"latency turn0={first:.2f}s -> turn{len(on)-1}={last:.2f}s "
            f"({growth:.2f}x) while prompt grew {ptok_growth:.2f}x -> "
            + ("PREFIX REUSED (incremental prefill)" if growth < 0.5 * ptok_growth
               else "NO REUSE (full re-prefill each turn)")
        )
        if isinstance(off, list) and len(off) >= 2:
            result["verdict"] += f" | cache_off last turn={off[-1]['sec']:.2f}s"
        print("\n" + result["verdict"])

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=2)
    print(f"wrote {args.out}")

    from rltool.proc import hard_exit

    hard_exit(0)


if __name__ == "__main__":
    main()
