"""Context-classification examples for DistilBERT (Part B).

Labeled mentions live in ``data/examples/context_{train,validation,test}.jsonl``.
Each line is one correctly marked phrase plus written assertion/timing/subject
labels. Mentions from the same conversation share ``conversation_id`` and stay
in one split. Test quotes are held out of training and model selection.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import TypedDict

_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "examples"
_SPLIT_FILES = {
    "train": _DATA_DIR / "context_train.jsonl",
    "validation": _DATA_DIR / "context_validation.jsonl",
    "test": _DATA_DIR / "context_test.jsonl",
}


class ContextExample(TypedDict):
    id: str
    conversation_id: str
    split: str
    category: str
    value: str
    speaker: str
    quote: str
    turn: str
    assertion: str
    timing: str
    subject: str


def format_context_text(
    *,
    category: str,
    value: str,
    speaker: str,
    quote: str,
    turn: str,
) -> str:
    """Single sequence DistilBERT can classify, matching homework tokenization."""
    return (
        f"Category: {category}. Value: {value}. Speaker: {speaker}. "
        f"Quote: {quote} Turn: {turn}"
    )


def _load_jsonl(path: Path, split: str) -> list[ContextExample]:
    rows: list[ContextExample] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            row = json.loads(text)
            if row.get("split") != split:
                raise ValueError(
                    f"{path}:{line_number} has split={row.get('split')!r}, expected {split!r}"
                )
            rows.append(row)
    return rows


@lru_cache(maxsize=1)
def handwritten_context_examples() -> list[ContextExample]:
    """All Part B labeled mentions, in train / validation / test order."""
    rows: list[ContextExample] = []
    for split, path in _SPLIT_FILES.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing Part B labels: {path}")
        rows.extend(_load_jsonl(path, split))
    return rows


def context_examples() -> list[ContextExample]:
    """Handwritten mentions used for DistilBERT training and NLP evaluation."""
    return handwritten_context_examples()


def examples_for_split(split: str) -> list[ContextExample]:
    if split not in _SPLIT_FILES:
        raise ValueError(f"Unknown split {split!r}. Use train, validation, or test.")
    return [ex for ex in context_examples() if ex["split"] == split]
