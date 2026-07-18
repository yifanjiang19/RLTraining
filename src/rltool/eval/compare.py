"""Compare two evaluation runs with paired statistics.

    python -m rltool.eval.compare --base results/base.json --treated results/trained.json

Produces the 2x2 the writeup needs and, more importantly, states whether each
delta is distinguishable from noise. At n=164 (HumanEval) a three-point move is
five problems; reporting it as an improvement without a test would be
overclaiming. See PLAN.md section 11.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rltool.eval.stats import compare_paired, minimum_detectable_effect


def outcomes(payload: dict, benchmark: str, arm: str) -> dict[str, bool]:
    block = payload.get("benchmarks", {}).get(benchmark, {}).get(arm)
    if not block:
        return {}
    return {r["task_id"]: bool(r["correct"]) for r in block["records"]}


def align(left: dict[str, bool], right: dict[str, bool]) -> tuple[list[bool], list[bool]]:
    """Pair by task_id. Anything present in only one run is dropped."""
    shared = sorted(set(left) & set(right))
    return [left[k] for k in shared], [right[k] for k in shared]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--treated", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    base = json.loads(args.base.read_text())
    treated = json.loads(args.treated.read_text())

    benchmarks = [b for b in base.get("benchmarks", {}) if b in treated.get("benchmarks", {})]
    report: dict = {"base": str(args.base), "treated": str(args.treated), "results": {}}

    print("=" * 100)
    print("TOOL vs NO-TOOL (within each model) -- does the tool help at all?")
    print("=" * 100)
    for label, payload in (("base", base), ("trained", treated)):
        for benchmark in benchmarks:
            no_tool = outcomes(payload, benchmark, "no_tool")
            tool = outcomes(payload, benchmark, "tool")
            if not no_tool or not tool:
                continue
            left, right = align(no_tool, tool)
            result = compare_paired(left, right, seed=args.seed)
            print(f"  {label:8s} {benchmark:10s} {result.summary()}")
            report["results"].setdefault(benchmark, {})[f"{label}_tool_vs_notool"] = vars(result)

    print()
    print("=" * 100)
    print("BASE vs TRAINED (within each arm) -- did RL help?")
    print("=" * 100)
    for arm in ("tool", "no_tool"):
        for benchmark in benchmarks:
            before = outcomes(base, benchmark, arm)
            after = outcomes(treated, benchmark, arm)
            if not before or not after:
                continue
            left, right = align(before, after)
            result = compare_paired(left, right, seed=args.seed)
            flag = "" if result.significant else "   <- within noise"
            print(f"  {arm:8s} {benchmark:10s} {result.summary()}{flag}")
            report["results"].setdefault(benchmark, {})[f"base_vs_trained_{arm}"] = vars(result)

    print()
    print("=" * 100)
    print("RESOLUTION -- smallest delta each benchmark can support (unpaired, 95%)")
    print("=" * 100)
    for benchmark in benchmarks:
        block = base["benchmarks"][benchmark]
        arm = "tool" if "tool" in block else next(iter(block))
        n = block[arm]["n"]
        print(f"  {benchmark:10s} n={n:5d}  minimum detectable effect ~{minimum_detectable_effect(n):.1%}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, default=str))
        print(f"\n==> wrote {args.out}")


if __name__ == "__main__":
    main()
