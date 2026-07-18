"""Verifiable reward for math: symbolic/numeric equivalence to a gold answer.

Primary path is `math_verify` (sympy-backed), which handles the cases string
matching gets wrong: 1/2 vs 0.5, \\frac{1}{2} vs \\dfrac{1}{2}, 2\\sqrt{2} vs
\\sqrt{8}, ordering inside sets and intervals.

A normalized string comparison runs as a fallback for the cases math_verify
declines to parse. Both verdicts are returned so the disagreement rate can be
logged -- a rising disagreement rate is an early signal that the model has found
an answer format the verifier mishandles, which is a reward-hacking surface.
"""

from __future__ import annotations

import dataclasses
import re

try:
    from math_verify import parse as mv_parse, verify as mv_verify

    _MATH_VERIFY_AVAILABLE = True
except ImportError:  # pragma: no cover
    _MATH_VERIFY_AVAILABLE = False


@dataclasses.dataclass
class MathVerdict:
    correct: bool
    method: str
    symbolic: bool | None
    string_match: bool
    extracted: str | None

    @property
    def disagreed(self) -> bool:
        return self.symbolic is not None and self.symbolic != self.string_match


_CLEAN_PATTERNS = [
    (r"\\left|\\right", ""),
    (r"\\!|\\,|\\;|\\:|\\quad|\\qquad", ""),
    (r"\\dfrac", r"\\frac"),
    (r"\\tfrac", r"\\frac"),
    (r"\$", ""),
    (r"\\%|%", ""),
    (r"\\text\{[^}]*\}", ""),
    (r"\\mbox\{[^}]*\}", ""),
    (r"^\\\((.*)\\\)$", r"\1"),
]

_UNIT_SUFFIXES = (
    "degrees", "degree", "cm", "mm", "km", "inches", "inch", "feet", "foot",
    "meters", "meter", "units", "unit", "dollars", "dollar", "cents",
)


def normalize_answer(text: str | None) -> str:
    """Aggressively normalize a math answer for string comparison."""
    if text is None:
        return ""
    out = text.strip()
    for pattern, replacement in _CLEAN_PATTERNS:
        out = re.sub(pattern, replacement, out)
    out = out.strip().strip(".").strip()

    lowered = out.lower()
    for suffix in _UNIT_SUFFIXES:
        if lowered.endswith(suffix):
            out = out[: len(out) - len(suffix)].strip()
            break

    # 1,234 -> 1234 (thousands separators only, not tuples like (1,2))
    if re.fullmatch(r"-?[\d,]+(\.\d+)?", out):
        out = out.replace(",", "")

    # Trailing ".0" on integers, and a leading "+".
    out = re.sub(r"^\+", "", out)
    if re.fullmatch(r"-?\d+\.0+", out):
        out = out.split(".")[0]

    out = re.sub(r"\s+", "", out)
    return out.lower()


def _string_equal(predicted: str | None, gold: str) -> bool:
    left, right = normalize_answer(predicted), normalize_answer(gold)
    if not left or not right:
        return False
    if left == right:
        return True
    # Numeric near-equality, for answers that differ only by float formatting.
    try:
        return abs(float(left) - float(right)) < 1e-6
    except ValueError:
        return False


def _symbolic_equal(predicted: str, gold: str) -> bool | None:
    if not _MATH_VERIFY_AVAILABLE:
        return None
    try:
        gold_parsed = mv_parse(f"${gold}$")
        pred_parsed = mv_parse(f"${predicted}$")
        if not gold_parsed or not pred_parsed:
            return None
        return bool(mv_verify(gold_parsed, pred_parsed))
    except Exception:
        # math_verify raises on plenty of malformed model output; that is a
        # "cannot decide", not a "wrong", so fall through to the string path.
        return None


def grade_math(predicted: str | None, gold: str) -> MathVerdict:
    """Grade an extracted answer against the gold answer."""
    if predicted is None or not predicted.strip():
        return MathVerdict(False, "no_answer", None, False, predicted)

    string_match = _string_equal(predicted, gold)
    symbolic = _symbolic_equal(predicted, gold)

    if symbolic is not None:
        # Union rather than symbolic-only: math_verify occasionally fails to
        # normalize a form that is plainly identical after string cleanup.
        correct = symbolic or string_match
        method = "symbolic" if symbolic else ("string" if string_match else "symbolic")
    else:
        correct = string_match
        method = "string"

    return MathVerdict(correct, method, symbolic, string_match, predicted)


def math_reward(predicted: str | None, gold: str) -> float:
    return 1.0 if grade_math(predicted, gold).correct else 0.0
