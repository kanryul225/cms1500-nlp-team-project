"""TODO B: assertion, temporal context, and subject resolution."""
from __future__ import annotations

import os
import re
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

from .context_data import format_context_text
from .schema import Finding, Turn

ASSERTION_LABELS = ("affirmed", "negated", "uncertain")
TIMING_LABELS = ("current", "historical", "planned", "unknown")
SUBJECT_LABELS = ("patient", "family", "other", "unknown")

CHECKPOINT_ENV = "CLAIM_CONTEXT_CHECKPOINT_DIR"
BACKEND_ENV = "CLAIM_CONTEXT_BACKEND"
DEFAULT_CHECKPOINT_DIR = Path("checkpoints/context")

_NEGATION_RE = re.compile(
    r"(?i)\b("
    r"no|not|never|without|denies|denied|deny|denying|negative|"
    r"doesn't|does not|don't|do not|didn't|did not|hasn't|has not|"
    r"haven't|have not|isn't|is not|wasn't|was not|aren't|are not|"
    r"free of|ruled out|rule[sd] out"
    r")\b"
)
_UNCERTAIN_RE = re.compile(
    r"(?i)\b("
    r"suspect|suspected|suspicion|possible|possibly|may|might|maybe|"
    r"could|likely|probable|probably|not sure|unsure|unclear|concern for|"
    r"rule out|differential|appears|seem|seems"
    r")\b"
)
_PLANNED_RE = re.compile(
    r"(?i)\b("
    r"will|going to|plan(?:ned|ning)?|schedule(?:d)?|next week|"
    r"next month|tomorrow|follow[- ]up|order(?:ing)?|recommend|"
    r"may do|should get"
    r")\b"
)
_HISTORICAL_RE = re.compile(
    r"(?i)\b("
    r"history of|hx of|previously|previous|years ago|year ago|"
    r"in the past|used to|as a child|childhood|former|last year|"
    r"had been|prior"
    r")\b"
)
_FAMILY_RE = re.compile(
    r"(?i)\b("
    r"father|mother|dad|mom|parent|parents|sister|brother|sibling|"
    r"grandmother|grandfather|grandma|grandpa|aunt|uncle|"
    r"husband|wife|spouse|son|daughter|family(?: history)?"
    r")\b"
)
_OTHER_RE = re.compile(
    r"(?i)\b(friend|coworker|co-worker|neighbour|neighbor|colleague|roommate)\b"
)
_ADMIN_CATEGORIES = {"patient_name", "birth_date", "sex", "service_date"}


def resolve_context(turns: list[Turn], findings: list[Finding]) -> list[Finding]:
    """Return the same finding IDs with assertion/timing/subject assessed.

    Distinguish negation, suspected diagnoses, family history, past conditions,
    and planned vs performed procedures. Keep uncertainty when unresolved.
    If extraction already populates these, validate that output here instead
    of making a second model call. Do not add facts without source evidence.
    """
    backend = os.environ.get(BACKEND_ENV, "auto").strip().lower() or "auto"
    if backend not in {"auto", "distilbert", "rules"}:
        raise ValueError(
            f"Unknown {BACKEND_ENV}={backend!r}. Use auto, distilbert, or rules."
        )
    if backend != "rules":
        try:
            return _resolve_with_distilbert(turns, findings)
        except (FileNotFoundError, ImportError):
            if backend == "distilbert":
                raise
    return _resolve_with_rules(turns, findings)


def _resolve_with_rules(turns: list[Turn], findings: list[Finding]) -> list[Finding]:
    sources = {turn.id: turn for turn in turns}
    assessed: list[Finding] = []
    for item in findings:
        if item.category in _ADMIN_CATEGORIES:
            assertion, timing, subject = "affirmed", "current", "patient"
        else:
            text, speaker = _mention_text(item, sources)
            assertion = _assert_label(text)
            timing = _timing_label(item.category, text, speaker)
            subject = _subject_label(text, speaker)
        assessed.append(replace(item, assertion=assertion, timing=timing, subject=subject))
    return assessed


def _mention_text(item: Finding, sources: dict[str, Turn]) -> tuple[str, str]:
    quotes = [ev.quote.strip() for ev in item.evidence if ev.quote.strip()]
    turns = [sources[ev.turn_id] for ev in item.evidence if ev.turn_id in sources]
    speaker = next((turn.speaker for turn in turns), "")
    if quotes:
        return " ".join(quotes), speaker
    if turns:
        return " ".join(turn.text for turn in turns), speaker
    return item.value, speaker


def _assert_label(text: str) -> str:
    if _UNCERTAIN_RE.search(text):
        return "uncertain"
    if _NEGATION_RE.search(text):
        return "negated"
    return "affirmed"


def _timing_label(category: str, text: str, speaker: str) -> str:
    planned = bool(_PLANNED_RE.search(text))
    historical = bool(_HISTORICAL_RE.search(text))
    if planned and historical:
        return "unknown"
    if planned:
        return "planned"
    if historical:
        return "historical"
    if speaker in {"", "unknown"} or category not in {"symptom", "diagnosis", "procedure"}:
        return "unknown"
    return "current"


def _subject_label(text: str, speaker: str) -> str:
    if _FAMILY_RE.search(text):
        return "family"
    if _OTHER_RE.search(text):
        return "other"
    if speaker in {"patient", "doctor", "provider", "clinician"}:
        return "patient"
    return "unknown"


_TASK_LABELS = (
    ("assertion", ASSERTION_LABELS),
    ("timing", TIMING_LABELS),
    ("subject", SUBJECT_LABELS),
)
_LABEL_FALLBACK = {"assertion": "uncertain", "timing": "unknown", "subject": "unknown"}


def _checkpoint_dir() -> Path:
    return Path(os.environ.get(CHECKPOINT_ENV, str(DEFAULT_CHECKPOINT_DIR)))


def _task_dir(task: str) -> Path:
    return _checkpoint_dir() / task


def distilbert_checkpoints_available() -> bool:
    return all((_task_dir(task) / "config.json").is_file() for task, _ in _TASK_LABELS)


def _missing_checkpoints() -> FileNotFoundError:
    return FileNotFoundError(
        "DistilBERT context checkpoints were not found. "
        f"Train with `python3 -m scripts.train_context` or set {CHECKPOINT_ENV}."
    )


@lru_cache(maxsize=1)
def _load_distilbert_bundle():
    if not distilbert_checkpoints_available():
        raise _missing_checkpoints()
    import torch

    from .distilbert import DistillBERT

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    bundle = {}
    for task, labels in _TASK_LABELS:
        model, tokenizer = DistillBERT(_task_dir(task), num_classes=len(labels)).get_tokenizer_and_model()
        model.to(device)
        model.eval()
        bundle[task] = (model, tokenizer, labels)
    return bundle, device


def _safe_label(labels: tuple[str, ...], index: int, fallback: str) -> str:
    return labels[index] if 0 <= index < len(labels) else fallback


def _resolve_with_distilbert(turns: list[Turn], findings: list[Finding]) -> list[Finding]:
    if not findings:
        return []
    from .distilbert import predict_label_ids

    bundle, device = _load_distilbert_bundle()
    sources = {turn.id: turn for turn in turns}
    texts = []
    for item in findings:
        text, speaker = _mention_text(item, sources)
        texts.append(
            format_context_text(
                category=item.category,
                value=item.value,
                speaker=speaker or "unknown",
                quote=item.evidence[0].quote if item.evidence else item.value,
                turn=text,
            )
        )
    predicted = {
        task: [
            _safe_label(labels, index, _LABEL_FALLBACK[task])
            for index in predict_label_ids(model, tokenizer, texts, device)
        ]
        for task, (model, tokenizer, labels) in bundle.items()
    }
    return [
        replace(
            item,
            assertion=predicted["assertion"][i],
            timing=predicted["timing"][i],
            subject=predicted["subject"][i],
        )
        for i, item in enumerate(findings)
    ]
