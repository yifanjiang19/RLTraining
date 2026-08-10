"""Precompute the file context each SWE-smith task's prompt needs.

For a single-turn "produce a patch" episode the model must see the buggy code.
Two things make the obvious approaches wrong:

  * Showing the dataset's `patch` would hand over the answer -- it IS the bug, so
    the model could emit its reverse and score 1.0 without reading anything.
    Only the FILE CONTENT AFTER the bug is injected may appear in the prompt.
  * Extracting that content per TASK means one container per task (14,915 of
    them). Tasks are grouped by image (median 120 per image), so we start one
    container per IMAGE, inject each task's bug in turn, and cat the touched
    files. That is ~89 container starts instead of ~15k.

The touched paths come from parsing the diff header, so no container is needed to
decide WHAT to read -- only to read the post-injection content.

Output adds `context` (the file bodies) and `files` (the paths) to the split, so
the training loader stays a plain parquet read with no container in the hot path.

    python scripts/build_swe_context.py --split train --limit 400
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

PREAMBLE = "source /opt/miniconda3/etc/profile.d/conda.sh && conda activate testbed && cd /testbed"
MAX_FILE_CHARS = 24_000     # a single huge file must not blow the context budget


def files_in_patch(patch: str) -> list[str]:
    """Paths a unified diff touches, from its `diff --git a/X b/X` headers."""
    return list(dict.fromkeys(re.findall(r"^diff --git a/(\S+) b/\S+", patch, re.M)))


def extract_for_image(image: str, tasks: list[dict], timeout: int) -> dict[str, dict]:
    """One container for the whole image; inject each task's bug and read its files."""
    out: dict[str, dict] = {}
    with tempfile.TemporaryDirectory(prefix="swectx-") as td:
        td_p = Path(td)
        plan = []
        for t in tasks:
            paths = files_in_patch(t["patch"])
            if not paths:
                continue
            (td_p / f"{t['instance_id']}.patch").write_text(t["patch"])
            plan.append((t["instance_id"], paths))
        if not plan:
            return out
        (td_p / "plan.json").write_text(json.dumps(plan))

        # For each task: apply bug -> print files with delimiters -> revert.
        script = f"""
{PREAMBLE}
python - <<'PYEOF'
import json, subprocess, sys, os
plan = json.load(open('/work/plan.json'))
for iid, paths in plan:
    p = f'/work/{{iid}}.patch'
    if subprocess.run(['git','apply',p],cwd='/testbed').returncode != 0:
        print(f'__TASK__ {{iid}} __ERR__'); continue
    print(f'__TASK__ {{iid}} __OK__')
    for path in paths:
        print(f'__FILE__ {{path}}')
        try:
            with open(os.path.join('/testbed',path), encoding='utf-8', errors='replace') as fh:
                sys.stdout.write(fh.read())
        except OSError as e:
            print(f'__MISSING__ {{e}}')
        print('__ENDFILE__')
    subprocess.run(['git','apply','-R',p],cwd='/testbed')
    subprocess.run(['git','checkout','--','.'],cwd='/testbed')
print('__DONE__')
PYEOF
""".strip()
        (td_p / "run.sh").write_text(script)
        cmd = ["podman", "run", "--rm", "--network=none", "--cpus=2", "--memory=4g",
               "-v", f"{td}:/work:ro,Z", f"docker.io/{image}", "bash", "/work/run.sh"]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            print(f"    TIMEOUT {image}")
            return out

        cur_iid = cur_path = None
        buf: list[str] = []
        files: dict[str, str] = {}
        for line in r.stdout.splitlines(True):
            s = line.rstrip("\n")
            if s.startswith("__TASK__"):
                if cur_iid and files:
                    out[cur_iid] = dict(files)
                parts = s.split()
                cur_iid = parts[1] if parts[2] == "__OK__" else None
                files, cur_path, buf = {}, None, []
            elif s.startswith("__FILE__"):
                cur_path = s.split(" ", 1)[1]
                buf = []
            elif s == "__ENDFILE__":
                if cur_path is not None:
                    files[cur_path] = "".join(buf)[:MAX_FILE_CHARS]
                cur_path, buf = None, []
            elif cur_path is not None:
                buf.append(line)
        if cur_iid and files:
            out[cur_iid] = dict(files)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "holdout"])
    ap.add_argument("--limit", type=int, default=0, help="cap tasks (0 = all)")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--only-pulled", action="store_true", default=True,
                    help="skip images not present locally (pull is still running)")
    args = ap.parse_args()

    import pandas as pd

    src = Path(f"data/agentic/swesmith_{args.split}.parquet")
    df = pd.read_parquet(src)

    if args.only_pulled:
        have = {l.split("/")[-1] for l in subprocess.run(
            ["podman", "images", "--format", "{{.Repository}}"],
            capture_output=True, text=True).stdout.split() if "swesmith" in l}
        df = df[df.image_name.str.split("/").str[-1].isin(have)]
        print(f"{args.split}: {len(df):,} tasks on {df.image_name.nunique()} locally-present images")

    if args.limit:
        # spread the cap across images rather than taking one repo's first N
        df = df.groupby("image_name", group_keys=False).head(
            max(1, args.limit // max(df.image_name.nunique(), 1)))
        df = df.head(args.limit)

    by_img: dict[str, list[dict]] = defaultdict(list)
    for r in df.to_dict("records"):
        by_img[r["image_name"]].append(r)

    ctx: dict[str, dict] = {}
    for i, (img, tasks) in enumerate(by_img.items(), 1):
        got = extract_for_image(img, tasks, args.timeout)
        ctx.update(got)
        print(f"  [{i}/{len(by_img)}] {img.split('/')[-1][:52]:52s} {len(got):4d}/{len(tasks):4d}")

    df = df[df.instance_id.isin(ctx)].copy()
    df["files"] = df.instance_id.map(lambda i: json.dumps(list(ctx[i])))
    df["context"] = df.instance_id.map(lambda i: json.dumps(ctx[i]))
    out = src.with_name(f"swesmith_{args.split}_ctx.parquet")
    df.to_parquet(out, index=False)
    print(f"\nwrote {out}: {len(df):,} tasks with context "
          f"({df.image_name.nunique()} images)")


if __name__ == "__main__":
    main()
