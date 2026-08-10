"""Read archived agentic rollouts — the repo's "read the rollouts" rule, for async RL.

CLAUDE.md: "Every significant finding in this project that turned out to be wrong
looked fine in the aggregate metrics and was only caught by reading model output."
The async trainer consumes trajectories and deletes them, so a sample is archived
to results/async/trajectories (every solved episode plus every Nth other one).

This decodes one back into a readable transcript, splitting the completion into
model spans (mask=1, trained) and observation spans (mask=0, NOT trained) so the
mask itself is visible. A mask bug is invisible in every metric and fatal.

    python scripts/show_trajectory.py --solved            # a solved episode
    python scripts/show_trajectory.py --list              # what is archived
    python scripts/show_trajectory.py --index 3 --full
"""

from __future__ import annotations

import argparse
import glob
import json
import os


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/async/trajectories")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--solved", action="store_true", help="pick a solved episode")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--full", action="store_true", help="do not truncate spans")
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.dir, "*.json")))
    if not files:
        raise SystemExit(f"no trajectories in {args.dir}")

    if args.list:
        n_s = sum(1 for f in files if os.path.basename(f).startswith("solved"))
        print(f"{len(files)} archived ({n_s} solved)")
        for i, f in enumerate(files[-40:]):
            d = json.load(open(f))
            print(f"  [{i}] r={d['reward']:.0f} turns={d['turns']:2d} "
                  f"tok={len(d['completion_ids']):5d} {d['task_id'][:56]}")
        return

    pool = [f for f in files if os.path.basename(f).startswith("solved")] if args.solved else files
    if not pool:
        raise SystemExit("no solved episodes archived yet")
    d = json.load(open(pool[args.index % len(pool)]))

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    ids, mask = d["completion_ids"], d["mask"]
    trainable = sum(mask)
    print("=" * 78)
    print(f"task    : {d['task_id']}")
    print(f"reward  : {d['reward']}   turns: {d['turns']}   status: {d['meta'].get('status')}")
    print(f"tokens  : prompt {len(d['prompt_ids'])} | completion {len(ids)} | "
          f"trainable {trainable} ({100*trainable/max(len(ids),1):.0f}%) | "
          f"observation {len(ids)-trainable}")
    print(f"policy  : v{d['policy_version']}   worker: {d['meta'].get('worker')}")
    print("=" * 78)

    spans, cur, curm = [], [ids[0]], mask[0]
    for i, m in zip(ids[1:], mask[1:]):
        if m == curm:
            cur.append(i)
        else:
            spans.append((curm, cur))
            cur, curm = [i], m
    spans.append((curm, cur))

    cut = 10**9 if args.full else 500
    for k, (m, span) in enumerate(spans):
        tag = "MODEL  (mask=1, TRAINED)" if m else "OUTPUT (mask=0, not trained)"
        print(f"\n─── {k:2d} {tag}  [{len(span)} tok] " + "─" * 20)
        print(tok.decode(span, skip_special_tokens=False)[:cut])


if __name__ == "__main__":
    main()
