"""Build the train and eval sets.

    python -m rltool.data.prepare --out data/

Pipeline: load -> metadata prefilter -> decontaminate -> shuffle -> write parquet.

The metadata prefilter is stage 1 of the two-stage difficulty filter in PLAN.md
section 2. It is free (MATH ships `level`, KodCode ships `gpt_pass_percentage`)
and removes the obvious tails before the expensive stage 2, which samples the
base model and needs a GPU. Prompts whose G rollouts all pass or all fail produce
exactly zero GRPO advantage, so this is throughput, not neatness.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from rltool.data import sources
from rltool.data.decontaminate import decontaminate
from rltool.data.schema import Example


def write_parquet(examples: list[Example], path: Path) -> None:
    import pandas as pd

    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([e.to_dict() for e in examples]).to_parquet(path, index=False)


def read_parquet(path: Path) -> list[Example]:
    import pandas as pd

    frame = pd.read_parquet(path)
    return [Example.from_dict(row) for row in frame.to_dict("records")]


def metadata_prefilter(
    examples: list[Example],
    max_math_level: int,
    kodcode_band: tuple[float, float],
) -> tuple[list[Example], dict[str, int]]:
    kept: list[Example] = []
    dropped = {"math_level": 0, "kodcode_difficulty": 0}

    for example in examples:
        if example.source == "math" and example.level is not None:
            if example.level > max_math_level:
                dropped["math_level"] += 1
                continue
        if example.source == "kodcode" and example.difficulty is not None:
            # `gpt_pass_percentage` is GPT's pass rate, not this model's, and the
            # two differ a lot. Measured on the base model, 150 sampled problems
            # per band, no-tool code prompt:
            #
            #   GPT band        pool   base model solves
            #   0.15-0.95       5661   48.0%
            #   >= 0.9          4448   52.0%
            #   == 1.0          3764   65.3%
            #
            # So the problems GPT always solves are still a real test for a 1.5B
            # model -- 65%, not 95% -- and the old 0.95 upper bound was discarding
            # 3764 usable problems on a difficulty proxy borrowed from a much
            # stronger model.
            #
            # Trade-off, recorded because it goes the other way: GRPO's advantage
            # is within-group spread, maximised at p=0.5, and 48.0% sat almost
            # exactly there. At 65.3% per-rollout variance is 0.227 against 0.250.
            # Dead groups stay negligible either way -- P(all 16 rollouts alike)
            # is ~0.1% at p=0.653 against ~0.005% at p=0.48 -- so the cost is a
            # slightly weaker gradient, not a missing one.
            low, high = kodcode_band
            # gpt_pass_percentage is sometimes 0-1 and sometimes 0-100 depending
            # on the row; normalize before banding rather than trusting the card.
            value = example.difficulty
            if value > 1.0:
                value /= 100.0
            if not (low <= value <= high):
                dropped["kodcode_difficulty"] += 1
                continue
        kept.append(example)
    return kept, dropped


def apply_source_ratios(
    examples: list[Example], ratios: dict[str, float], seed: int
) -> tuple[list[Example], dict[str, int]]:
    """Downsample each source so the mix hits the requested proportions exactly.

    The total is set by the SCARCEST source relative to its share:
    total = min over sources of (pool_i / ratio_i). Anything larger would need
    upsampling, which would repeat problems within a run and let the policy see
    the same prompt in two different groups.

    Downsampling only. If a source has fewer rows than its share requires, the
    whole mix shrinks to match rather than that source being quietly
    over-represented.

    Seeded, so a config reproduces its dataset.
    """
    by_source: dict[str, list[Example]] = defaultdict(list)
    for example in examples:
        by_source[example.source].append(example)

    total = min(
        (len(by_source.get(name, [])) / share
         for name, share in ratios.items() if share > 0),
        default=0.0,
    )

    rng = random.Random(seed)
    out: list[Example] = []
    counts: dict[str, int] = {}
    for name, share in ratios.items():
        pool = by_source.get(name, [])
        want = int(round(total * share))
        take = pool if want >= len(pool) else rng.sample(pool, want)
        counts[name] = len(take)
        out.extend(take)
    rng.shuffle(out)
    return out, counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-math-level", type=int, default=3,
                        help="MATH levels above this are dropped (1=easy, 5=hardest)")
    parser.add_argument("--kodcode-band", type=float, nargs=2, default=(0.999, 1.0),
                        help="keep KodCode problems whose gpt_pass_percentage falls "
                             "in this band. Default keeps only pass-rate 1.0 "
                             "(3764 problems); see the note in metadata_prefilter")
    parser.add_argument("--max-per-source", type=int, default=None)
    parser.add_argument("--source-parquet", action="append", default=[],
                        metavar="SOURCE=PATH",
                        help="replace a source's loader with a prepared parquet, "
                             "e.g. deepscaler=data/solvable_deepscaler.parquet. "
                             "Used for sources that have been pre-screened; the "
                             "file must already be decontaminated, and it is "
                             "decontaminated again here anyway.")
    parser.add_argument("--source-ratios", default=None,
                        help="exact training mix, e.g. "
                             "'deepscaler=0.25,gsm8k=0.15,math=0.10,kodcode=0.40,"
                             "mbpp=0.10'. Downsamples each source; the total is "
                             "capped by the scarcest source relative to its share.")
    args = parser.parse_args()

    random.seed(args.seed)
    stats: dict[str, object] = {"seed": args.seed}

    print("==> loading evaluation sets (held out, never trained on)")
    eval_sets = {name: loader(None) for name, loader in sources.EVAL_LOADERS.items()}
    for name, examples in eval_sets.items():
        print(f"    {name:10s} {len(examples):5d}")
        write_parquet(examples, args.out / "eval" / f"{name}.parquet")
    stats["eval_sizes"] = {k: len(v) for k, v in eval_sets.items()}

    overrides = {}
    for spec in args.source_parquet:
        name, _, path = spec.partition("=")
        overrides[name.strip()] = Path(path)

    print("==> loading training sources")
    train: list[Example] = []
    per_source = {}
    for name, loader in sources.TRAIN_LOADERS.items():
        if name in overrides:
            examples = read_parquet(overrides[name])
            print(f"    {name:12s} {len(examples):5d}  <- {overrides[name]}")
            per_source[name] = len(examples)
            train.extend(examples)
            continue
        examples = loader(args.max_per_source)
        per_source[name] = len(examples)
        print(f"    {name:10s} {len(examples):5d}")
        train.extend(examples)
    stats["raw_per_source"] = per_source

    print("==> metadata prefilter")
    train, prefilter_dropped = metadata_prefilter(
        train, args.max_math_level, tuple(args.kodcode_band)
    )
    print(f"    dropped {prefilter_dropped} -> {len(train)} remain")
    stats["prefilter_dropped"] = prefilter_dropped

    print("==> decontaminating against all four eval sets")
    all_eval = [e for examples in eval_sets.values() for e in examples]
    train, report = decontaminate(train, all_eval)
    print("    " + report.summary().replace("\n", "\n    "))
    stats["decontamination"] = {
        "total": report.total,
        "kept": report.kept,
        "dropped_exact": report.dropped_exact,
        "dropped_ngram": report.dropped_ngram,
        "hits": report.examples[:50],
    }

    random.shuffle(train)
    if args.source_ratios:
        ratios = {}
        for part in args.source_ratios.split(","):
            name, _, value = part.partition("=")
            ratios[name.strip()] = float(value)
        total_share = sum(ratios.values())
        if abs(total_share - 1.0) > 1e-6:
            raise SystemExit(f"--source-ratios must sum to 1.0, got {total_share}")
        print("==> applying source ratios")
        train, ratio_counts = apply_source_ratios(train, ratios, args.seed)
        for name, count in ratio_counts.items():
            print(f"    {name:12s} {count:6d}  ({count / max(len(train), 1):5.1%})")
        stats["source_ratios"] = ratios
        stats["after_ratios"] = ratio_counts

    write_parquet(train, args.out / "train.parquet")

    by_type: dict[str, int] = {}
    by_source: dict[str, int] = {}
    for example in train:
        by_type[example.task_type] = by_type.get(example.task_type, 0) + 1
        by_source[example.source] = by_source.get(example.source, 0) + 1
    stats["final"] = {"total": len(train), "by_type": by_type, "by_source": by_source}

    (args.out / "stats.json").write_text(json.dumps(stats, indent=2, default=str))
    print(f"\n==> wrote {len(train)} train examples to {args.out / 'train.parquet'}")
    print(f"    by type:   {by_type}")
    print(f"    by source: {by_source}")
    print(f"    stats:     {args.out / 'stats.json'}")


if __name__ == "__main__":
    main()
