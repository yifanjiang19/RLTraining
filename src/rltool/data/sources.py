"""Loaders normalizing every source into `Example`.

All datasets are from the take-home's own suggestion lists:

  math  GSM8K train + MATH train    (its first suggestion, "for a quick baseline")
  code  KodCode RL split + MBPP     (both on its coding list)

Choices *within* those lists are argued in PLAN.md section 2: KodCode over
DeepCoder because ~90% of DeepCoder is stdin/stdout while the required evals are
function-call style; GSM8K/MATH train over DeepScaleR because DeepScaleR is
competition math and would produce mostly all-fail GRPO groups at 1.5B.
"""

from __future__ import annotations

import ast
import re

from rltool.data.schema import Example

MATH_REPO = "nlile/hendrycks-MATH-benchmark"  # 12000 train / 500 test (= MATH-500)
GSM8K_REPO = "openai/gsm8k"
KODCODE_REPO = "KodCode/KodCode-Light-RL-10K"
MBPP_REPO = "google-research-datasets/mbpp"
DEEPSCALER_REPO = "agentica-org/DeepScaleR-Preview-Dataset"
GSM_HARD_REPO = "reasoning-machines/gsm-hard"
HUMANEVAL_REPO = "openai/openai_humaneval"


def _load(repo: str, config: str | None, split: str):
    from datasets import load_dataset

    return load_dataset(repo, config, split=split) if config else load_dataset(repo, split=split)


# ---------------------------------------------------------------- math


def _gsm8k_answer(raw: str) -> str:
    """GSM8K answers end with '#### <final>' after the reasoning trace."""
    if "####" in raw:
        return raw.split("####")[-1].strip().replace(",", "")
    return raw.strip()


def load_gsm8k(split: str = "train", limit: int | None = None) -> list[Example]:
    rows = _load(GSM8K_REPO, "main", split)
    out = []
    for i, row in enumerate(rows):
        if limit and i >= limit:
            break
        out.append(
            Example(
                task_id=f"gsm8k-{split}-{i}",
                task_type="math",
                source="gsm8k",
                question=row["question"].strip(),
                answer=_gsm8k_answer(row["answer"]),
            )
        )
    return out


def load_math(split: str = "train", limit: int | None = None) -> list[Example]:
    """MATH. The `test` split of this mirror is exactly MATH-500."""
    rows = _load(MATH_REPO, None, split)
    out = []
    for i, row in enumerate(rows):
        if limit and i >= limit:
            break
        answer = (row.get("answer") or "").strip()
        if not answer:
            continue  # a handful of rows have no extractable answer; drop them
        level = row.get("level")
        if isinstance(level, str):
            digits = re.findall(r"\d+", level)
            level = int(digits[0]) if digits else None
        out.append(
            Example(
                task_id=f"math-{split}-{i}",
                task_type="math",
                source="math500" if split == "test" else "math",
                question=row["problem"].strip(),
                answer=answer,
                level=level,
            )
        )
    return out


# ---------------------------------------------------------------- code


def load_deepscaler(limit: int | None = None) -> list[Example]:
    """DeepScaleR-Preview: 40,315 competition math problems with short answers.

    An aggregate of AIME, AMC, Omni-MATH and STILL, which is why it MUST go
    through the decontamination pipeline rather than being appended to the
    parquet. Measured against MATH-500 + GSM8K test: 65 overlaps, of which 6 are
    verbatim (e.g. deepscaler-6417 ~ math-test-489). 0.16% -- small, but every one
    is a graded test problem, and prepare.py drops them.

    6 rows carry an empty problem or answer and are skipped; the schema validator
    catches them otherwise.

    No `level` or difficulty field, so the difficulty prefilter that MATH gets
    does not apply here.
    """
    rows = _load(DEEPSCALER_REPO, None, "train")
    out = []
    for i, row in enumerate(rows):
        if limit and len(out) >= limit:
            break
        question = (row.get("problem") or "").strip()
        answer = str(row.get("answer") or "").strip()
        if not question or not answer:
            continue
        out.append(
            Example(
                task_id=f"deepscaler-{i}",
                task_type="math",
                source="deepscaler",
                question=question,
                answer=answer,
            )
        )
    return out


def load_gsm_hard(limit: int | None = None) -> list[Example]:
    """GSM-Hard: the 1319 GSM8K test problems with large numbers substituted.

    EVAL ONLY. Same problems as gsm8k test, so it must never enter training --
    it is registered in EVAL_LOADERS, and prepare.py decontaminates the training
    sources against every eval set including this one.

    Why it is worth reporting: the substitution ("4933828" where GSM8K said
    "four") is designed to defeat mental arithmetic while leaving the reasoning
    unchanged. That makes it the cleanest available test of whether tool use is
    load-bearing. Every other math benchmark here is solvable without the tool,
    which is exactly why measured tool use decays to 0.35 on GSM8K while accuracy
    still rises.

    `target` is a float (-9867630.0, 3431580.0). Kept verbatim; grade_math
    normalises "3431580", "3431580.0" and "3,431,580" to the same value --
    verified, all three grade correct against the float gold.

    The `code` field is a reference solution and is deliberately ignored: showing
    it would hand over the method.
    """
    rows = _load(GSM_HARD_REPO, None, "train")
    out = []
    for i, row in enumerate(rows):
        if limit and len(out) >= limit:
            break
        question = (row.get("input") or "").strip()
        target = row.get("target")
        if not question or target is None:
            continue
        out.append(
            Example(
                task_id=f"gsmhard-{i}",
                task_type="math",
                source="gsm_hard",
                question=question,
                answer=str(target),
            )
        )
    return out


def _signature_from_source(source: str) -> str | None:
    """First top-level `def` line, via AST so decorators and defaults survive."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = ast.unparse(node.args) if hasattr(ast, "unparse") else ""
            return f"def {node.name}({args}):"
    return None


def _name_from_assert(statement: str) -> str | None:
    match = re.search(r"assert\s+([A-Za-z_]\w*)\s*\(", statement)
    return match.group(1) if match else None


def load_kodcode(limit: int | None = None) -> list[Example]:
    rows = _load(KODCODE_REPO, None, "train")
    out = []
    for i, row in enumerate(rows):
        if limit and len(out) >= limit:
            break
        test = (row.get("test") or "").strip()
        if not test or "def test_" not in test:
            continue
        info = row.get("test_info") or []
        signature = None
        if isinstance(info, list) and info:
            signature = (info[0] or {}).get("function_declaration")
        signature = signature or _signature_from_source(row.get("solution") or "")
        if not signature:
            continue  # without a signature the model cannot match the test's import

        pass_pct = row.get("gpt_pass_percentage")
        out.append(
            Example(
                task_id=f"kodcode-{row.get('question_id', i)}",
                task_type="code",
                source="kodcode",
                question=(row.get("question") or "").strip(),
                test_kind="pytest",
                test_payload=test,
                signature=signature,
                difficulty=float(pass_pct) if pass_pct is not None else None,
            )
        )
    return out


def load_mbpp(split: str = "train", limit: int | None = None) -> list[Example]:
    """MBPP `full` config. Splits verified disjoint by task_id:
    prompt 1-10, test 11-510, validation 511-600, train 601-974.
    """
    rows = _load(MBPP_REPO, "full", split)
    out = []
    for i, row in enumerate(rows):
        if limit and len(out) >= limit:
            break
        tests = list(row.get("test_list") or [])
        if not tests:
            continue
        signature = _signature_from_source(row.get("code") or "")
        if not signature:
            name = _name_from_assert(tests[0])
            if not name:
                continue
            signature = f"def {name}(...):"
        setup = list(row.get("test_setup_code") or [])
        payload = ([setup] if isinstance(setup, str) and setup else []) + tests
        out.append(
            Example(
                task_id=f"mbpp-{row.get('task_id', i)}",
                task_type="code",
                source="mbpp",
                question=(row.get("text") or row.get("prompt") or "").strip(),
                test_kind="asserts",
                test_payload=payload,
                signature=signature,
            )
        )
    return out


def load_humaneval(limit: int | None = None) -> list[Example]:
    rows = _load(HUMANEVAL_REPO, None, "test")
    out = []
    for i, row in enumerate(rows):
        if limit and i >= limit:
            break
        out.append(
            Example(
                task_id=row["task_id"],
                task_type="code",
                source="humaneval",
                # HumanEval's prompt is the stub plus docstring: it already
                # carries the signature, so no extra signature line is added.
                question=row["prompt"].rstrip(),
                test_kind="check",
                test_payload=row["test"],
                entry_point=row["entry_point"],
            )
        )
    return out


TRAIN_LOADERS = {
    "gsm8k": lambda n: load_gsm8k("train", n),
    "math": lambda n: load_math("train", n),
    # 40k competition problems. Registered here rather than appended to the
    # parquet so it passes through decontamination -- it aggregates Omni-MATH and
    # STILL and carries 65 overlaps with MATH-500, 6 of them verbatim.
    "deepscaler": load_deepscaler,
    "kodcode": load_kodcode,
    "mbpp": lambda n: load_mbpp("train", n),
}

EVAL_LOADERS = {
    "gsm8k": lambda n: load_gsm8k("test", n),
    # Same problems as gsm8k test with large numbers substituted. Held out like
    # any other eval set; training is decontaminated against it.
    "gsm_hard": load_gsm_hard,
    "math500": lambda n: load_math("test", n),
    "humaneval": load_humaneval,
    "mbpp": lambda n: load_mbpp("test", n),
}
