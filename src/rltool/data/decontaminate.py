"""Remove training examples that overlap the held-out evaluation benchmarks.

Two detectors, because they fail differently:

  exact   normalized text equality -- catches verbatim reuse across mirrors
  ngram   8-gram Jaccard-style containment -- catches paraphrase and reformatting

KodCode is the highest-risk source here: it was partly synthesized with
HumanEval/MBPP in view, and the RL split (KodCode-Light-RL-10K) does *not* carry
the `benchmark_similarity` / `filter_reason` annotations that KodCode-V1 has, so
there is nothing upstream to lean on. Verified against its feature list.

The drop counts this reports belong in the writeup.
"""

from __future__ import annotations

import dataclasses
import re
from collections import defaultdict

from rltool.data.schema import Example

NGRAM_SIZE = 8
NGRAM_CONTAINMENT_THRESHOLD = 0.5


@dataclasses.dataclass
class DecontaminationReport:
    total: int
    kept: int
    dropped_exact: int
    dropped_ngram: int
    examples: list[tuple[str, str, str]]  # (train_id, eval_id, reason)

    @property
    def dropped(self) -> int:
        return self.dropped_exact + self.dropped_ngram

    def summary(self) -> str:
        pct = 100.0 * self.dropped / max(self.total, 1)
        lines = [
            f"decontamination: {self.total} -> {self.kept} kept "
            f"({self.dropped} dropped, {pct:.2f}%)",
            f"  exact matches: {self.dropped_exact}",
            f"  {NGRAM_SIZE}-gram overlap: {self.dropped_ngram}",
        ]
        for train_id, eval_id, reason in self.examples[:5]:
            lines.append(f"  e.g. {train_id} ~ {eval_id} ({reason})")
        return "\n".join(lines)


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _ngrams(text: str, size: int = NGRAM_SIZE) -> set[str]:
    words = normalize_text(text).split()
    if len(words) < size:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + size]) for i in range(len(words) - size + 1)}


def decontaminate(
    train: list[Example],
    evaluation: list[Example],
    ngram_threshold: float = NGRAM_CONTAINMENT_THRESHOLD,
) -> tuple[list[Example], DecontaminationReport]:
    exact_index: dict[str, str] = {}
    ngram_index: dict[str, set[str]] = defaultdict(set)

    for example in evaluation:
        text = example.question
        exact_index.setdefault(normalize_text(text), example.task_id)
        for gram in _ngrams(text):
            ngram_index[gram].add(example.task_id)

    kept: list[Example] = []
    hits: list[tuple[str, str, str]] = []
    dropped_exact = dropped_ngram = 0

    for example in train:
        normalized = normalize_text(example.question)
        if normalized in exact_index:
            dropped_exact += 1
            hits.append((example.task_id, exact_index[normalized], "exact"))
            continue

        grams = _ngrams(example.question)
        if grams:
            counts: dict[str, int] = defaultdict(int)
            for gram in grams:
                for eval_id in ngram_index.get(gram, ()):
                    counts[eval_id] += 1
            if counts:
                eval_id, count = max(counts.items(), key=lambda kv: kv[1])
                containment = count / len(grams)
                if containment >= ngram_threshold:
                    dropped_ngram += 1
                    hits.append((example.task_id, eval_id, f"{containment:.0%} {NGRAM_SIZE}-gram"))
                    continue

        kept.append(example)

    report = DecontaminationReport(
        total=len(train),
        kept=len(kept),
        dropped_exact=dropped_exact,
        dropped_ngram=dropped_ngram,
        examples=hits,
    )
    return kept, report
