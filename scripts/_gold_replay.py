"""Validate the SWE-bench Pro grader by replaying the GOLD patch.

If the official fix does not score 1.0, the harness is measuring something other
than what it claims and every number from it is void. Run this after any change
to eval/swebench_pro.py, and after re-pulling images.

It caught two real bugs:
  * `fail_to_pass` mis-parsed -- the dataset stores those columns as JSON on some
    rows and as a Python repr on others, so a json-only parse collapsed the whole
    list into ONE bogus test name and even the gold patch read f2p 0/1.
  * transient podman failures being scored 0 instead of reported as errors.

    python scripts/_gold_replay.py                 # one instance per language
    python scripts/_gold_replay.py --per-lang 3
"""

from __future__ import annotations

import argparse
import asyncio
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


async def main_async(args):
    import pandas as pd

    from rltool.eval.swebench_pro import SwebpTask, grade

    d = pd.read_parquet(args.data)
    have = subprocess.run(["podman", "images", "--format", "{{.Repository}}:{{.Tag}}"],
                          capture_output=True, text=True).stdout
    d = d[d.dockerhub_tag.apply(lambda t: f"jefzda/sweap-images:{t}" in have)]
    if not len(d):
        raise SystemExit("no benchmark images pulled; run scripts/_pull_bench_images.sh")

    rows = []
    for _, g in d.groupby("repo_language"):
        rows.extend(g.head(args.per_lang).to_dict("records"))

    ok = bad = 0
    for row in rows:
        t = SwebpTask.from_row(row)
        v = await grade(t, row["patch"])
        good = v.reward > 0
        ok, bad = ok + good, bad + (not good)
        print(f"  {t.language:7s} {'PASS' if good else '*** FAIL ***':12s} "
              f"f2p={v.f2p_passed}/{v.f2p_total} p2p={v.p2p_passed}/{v.p2p_total} "
              f"{t.instance_id[:52]}", flush=True)
        if not good and v.detail:
            print(f"          {v.detail[:200]}", flush=True)

    print(f"\n  gold replay: {ok} pass, {bad} fail")
    if bad:
        print("  GRADER IS NOT TRUSTWORTHY -- do not report scores until this is green")
    return 1 if bad else 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/bench/swebench_pro_subset.parquet")
    ap.add_argument("--per-lang", type=int, default=1)
    args = ap.parse_args()
    raise SystemExit(asyncio.run(main_async(args)))


if __name__ == "__main__":
    main()
