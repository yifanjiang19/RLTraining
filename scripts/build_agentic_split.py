"""Build the agentic RL training split from SWE-smith, held out BY IMAGE.

Two decisions here are load-bearing and both are easy to get silently wrong.

1. HOLD OUT WHOLE IMAGES, NOT TASKS. SWE-smith's 59,136 tasks come from only 222
   Docker images, median 120 tasks per image. A task-level split puts tasks from
   the same repo -- same code, same test framework, often the same bug template
   (`func_basic`, `combine_file`, ...) -- on both sides, so the held-out number
   measures memorisation of a repo rather than generalisation. Splitting by image
   is the difference between a number you can report and one you cannot.

2. EXCLUDE UPSTREAM REPOS THAT APPEAR IN THE EVAL SETS. SWE-smith image names
   encode the upstream project (`swesmith.x86_64.<org>_1776_<repo>.<sha>`), and
   SWE-bench Pro is built from real repos too. Training on a repo we later grade
   on is contamination even though the task instances differ. Any image whose
   upstream org/repo matches a SWE-bench Pro repo is dropped from BOTH sides.

Sizing: the holdout must be large enough to resolve the effect we expect. At
p~0.3, n=89 (Terminal-Bench's whole task count) resolves only ~13.6pp at 80%
power; n>=250 resolves ~8pp. So we target >=300 holdout tasks and cap the
per-image contribution so one large repo cannot dominate the metric.

    python scripts/build_agentic_split.py --holdout-tasks 400
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import re
from pathlib import Path


def upstream_of(image_name: str) -> str:
    """`jyangballin/swesmith.x86_64.oauthlib_1776_oauthlib.1fd52536` -> `oauthlib/oauthlib`.

    SWE-smith encodes `org__repo` as `org_1776_repo` (1776 == the `__` escape).
    """
    tail = image_name.split("swesmith.x86_64.", 1)[-1]
    tail = re.sub(r"\.[0-9a-f]{6,}$", "", tail)          # strip trailing sha
    if "_1776_" in tail:
        org, repo = tail.split("_1776_", 1)
        return f"{org}/{repo}".lower()
    return tail.lower()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout-tasks", type=int, default=400,
                    help="target size of the held-out set (>=250 for ~8pp resolution)")
    ap.add_argument("--max-per-image", type=int, default=40,
                    help="cap a single image's contribution to the holdout")
    ap.add_argument("--max-f2p", type=int, default=50,
                    help="reject tasks with more FAIL_TO_PASS tests (not single fixes)")
    ap.add_argument("--max-p2p", type=int, default=300,
                    help="reject tasks whose regression suite is too slow to grade per rollout")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("data/agentic"))
    args = ap.parse_args()

    from datasets import load_dataset

    ds = load_dataset("SWE-bench/SWE-smith", split="train")
    print(f"SWE-smith: {len(ds):,} tasks")

    # --- contamination guard: drop upstream repos that appear in the eval sets ---
    pro = load_dataset("ScaleAI/SWE-bench_Pro", split="test")
    eval_repos = {r.lower() for r in pro["repo"]}
    eval_names = {r.split("/")[-1] for r in eval_repos}
    print(f"SWE-bench Pro repos to exclude: {len(eval_repos)}")

    rows = ds.to_list()
    for r in rows:
        r["_upstream"] = upstream_of(r["image_name"])

    kept, dropped = [], collections.Counter()
    for r in rows:
        up = r["_upstream"]
        if up in eval_repos or up.split("/")[-1] in eval_names:
            dropped[up] += 1
            continue
        kept.append(r)
    if dropped:
        print(f"  dropped {sum(dropped.values())} tasks from {len(dropped)} contaminated repos: "
              f"{', '.join(list(dropped)[:6])}")
    else:
        print("  no overlap with SWE-bench Pro repos")

    # --- usability filter, applied BEFORE the split ---
    # Applying it afterwards silently guts the holdout: only 24% of a size-strided
    # holdout had a problem statement, so 402 tasks collapsed to 98 across 4 images
    # -- under the >=250 needed to resolve ~8pp, and too few images to support a
    # generalisation claim at all. Three rejects, all measured on this corpus:
    #   * 30% of tasks have an EMPTY problem_statement (the agent is told nothing
    #     about the bug, so the task is only solvable by exploration)
    #   * F2P outliers (p99=1182, max 7025) are not single bug fixes
    #   * P2P is p90=1983 and max 17847 tests; grading those per rollout costs
    #     minutes and would dominate step time
    def usable(r) -> bool:
        if not (r.get("problem_statement") or "").strip():
            return False
        if not 1 <= len(r["FAIL_TO_PASS"]) <= args.max_f2p:
            return False
        return len(r["PASS_TO_PASS"]) <= args.max_p2p

    before = len(kept)
    kept = [r for r in kept if usable(r)]
    print(f"  usability filter: {before:,} -> {len(kept):,} tasks "
          f"(non-empty statement, F2P<={args.max_f2p}, P2P<={args.max_p2p})")

    by_image: dict[str, list] = collections.defaultdict(list)
    for r in kept:
        by_image[r["image_name"]].append(r)
    print(f"  {len(kept):,} tasks across {len(by_image)} images")

    # --- choose holdout images, stratified across repo size ---
    # Sampling only big repos would make the holdout easy-and-narrow; only small
    # ones would make it noisy. Walk the size-sorted list at a fixed stride.
    rng = random.Random(args.seed)
    sizes = sorted(by_image.items(), key=lambda kv: len(kv[1]))
    holdout_imgs: list[str] = []
    n_hold = 0
    stride = max(1, len(sizes) // 40)
    for i in range(0, len(sizes), stride):
        name, items = sizes[i]
        if len(items) < 8:            # too small to contribute a stable estimate
            continue
        holdout_imgs.append(name)
        n_hold += min(len(items), args.max_per_image)
        if n_hold >= args.holdout_tasks:
            break

    hold_set = set(holdout_imgs)
    holdout, train = [], []
    for img, items in by_image.items():
        if img in hold_set:
            rng.shuffle(items)
            holdout.extend(items[: args.max_per_image])
        else:
            train.extend(items)

    # sanity: the two sides must not share an image (the whole point)
    assert not ({r["image_name"] for r in train} & {r["image_name"] for r in holdout})

    rng.shuffle(train)
    args.out.mkdir(parents=True, exist_ok=True)

    import pandas as pd

    for name, part in (("train", train), ("holdout", holdout)):
        df = pd.DataFrame(part).drop(columns=["_upstream"])
        # Serialise list columns to JSON strings. Written as native parquet LIST
        # columns, pandas produces chunked nested arrays that pyarrow then refuses
        # to read back:
        #   ArrowNotImplementedError: Nested data conversions not implemented for
        #   chunked array outputs
        # -- i.e. the file writes fine and fails only on load. This also matches
        # the convention already used in data/schema.py, where test payloads are
        # JSON strings rather than nested types.
        for col in ("FAIL_TO_PASS", "PASS_TO_PASS"):
            if col in df.columns:
                df[col] = df[col].map(lambda v: json.dumps(list(v)))
        path = args.out / f"swesmith_{name}.parquet"
        df.to_parquet(path, index=False)
        kinds = collections.Counter(i.rsplit("__", 1)[-1].split("_")[0] for i in df["instance_id"])
        print(f"  {name:8s} {len(df):6,} tasks / {df['image_name'].nunique():3d} images "
              f"-> {path}  kinds={len(kinds)}")

    stats = {
        "source": "SWE-bench/SWE-smith",
        "total_tasks": len(ds),
        "excluded_contaminated": sum(dropped.values()),
        "excluded_repos": sorted(dropped),
        "train_tasks": len(train), "train_images": len({r["image_name"] for r in train}),
        "holdout_tasks": len(holdout), "holdout_images": len(hold_set),
        "holdout_image_names": sorted(hold_set),
        "split": "by image (never by task)",
        "seed": args.seed, "max_per_image": args.max_per_image,
        "max_f2p": args.max_f2p, "max_p2p": args.max_p2p,
    }
    (args.out / "split_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"  wrote {args.out/'split_stats.json'}")


if __name__ == "__main__":
    main()
