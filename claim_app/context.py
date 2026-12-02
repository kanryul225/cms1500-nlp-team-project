"""Member B context models/rules integrated with source spans and full fields."""
from __future__ import annotations

import os
import re
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

from .context_data import format_context_text
from .form_fields import CLINICAL_CATEGORIES, FIELD_DEFINITIONS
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
_FORM_SUBJECTS = {d.category: d.subjects for d in FIELD_DEFINITIONS}
_CLAUSE_BOUNDARY = re.compile(
    r"(?<=[.!?;])\s+|,\s*|\b(?:but|however|whereas)\b|"
    r"\band\s+(?=(?:I|we|he|she|my|the patient|they|you)\b)", re.I
)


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
        text, speaker = _mention_text(item, sources)
        if not text:
            assertion, timing, subject = "uncertain", "unknown", "unknown"
        else:
            assertion = _assert_label(text)
            timing = _timing_label(item.category, text, speaker)
            subject = _subject_label(text, speaker)
            if item.category in _FORM_SUBJECTS:
                subjects = _FORM_SUBJECTS[item.category]
                # Organization/insured labels are schema roles, not additional
                # classes in the existing four-class clinical subject head.
                if len(subjects) == 1 and subjects[0] != "patient":
                    subject = subjects[0]
                if timing == "unknown" and speaker != "unknown":
                    timing = "current"
        assessed.append(replace(item, assertion=assertion, timing=timing, subject=subject))
    return assessed


def _mention_text(item: Finding, sources: dict[str, Turn]) -> tuple[str, str]:
    scopes = []
    speaker = "unknown"
    for ev in item.evidence:
        source = sources.get(ev.turn_id)
        if source is None or not ev.quote.strip() or ev.quote not in source.text:
            continue
        speaker = source.speaker
        if ev.start is not None or ev.end is not None:
            if type(ev.start) is not int or type(ev.end) is not int or not 0 <= ev.start < ev.end <= len(source.text):
                continue
            text, start, end = source.text, ev.start, ev.end
        else:
            text = ev.quote
            matches = list(re.finditer(re.escape(item.value), text, re.I))
            if len(matches) > 1:
                # Repeated values in a full-turn quote need explicit offsets;
                # selecting the first occurrence can reverse family/negation.
                continue
            if not matches:
                scopes.append(text)  # Normalized legacy values may differ.
                continue
            start, end = matches[0].span()
        left = 0
        selected = None
        for boundary in _CLAUSE_BOUNDARY.finditer(text):
            if left <= start and end <= boundary.start():
                selected = text[left:boundary.start()]
                break
            left = boundary.end()
        if selected is None and left <= start and end <= len(text):
            selected = text[left:]
        if selected and selected.strip():
            scopes.append(selected.strip())
    return " ".join(dict.fromkeys(scopes)), speaker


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
    if speaker in {"", "unknown"} or category not in CLINICAL_CATEGORIES:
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


@lru_cache(maxsize=2)
def _load_distilbert_bundle(checkpoint_root: str):
    if not distilbert_checkpoints_available():
        raise _missing_checkpoints()
    import torch

    from .distilbert import DistillBERT

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    bundle = {}
    for task, labels in _TASK_LABELS:
        model, tokenizer = DistillBERT(Path(checkpoint_root) / task, num_classes=len(labels)).get_tokenizer_and_model()
        model.to(device)
        model.eval()
        bundle[task] = (model, tokenizer, labels)
    return bundle, device


def _safe_label(labels: tuple[str, ...], index: int, fallback: str) -> str:
    return labels[index] if 0 <= index < len(labels) else fallback


def _resolve_with_distilbert(turns: list[Turn], findings: list[Finding]) -> list[Finding]:
    if not findings:
        return []
    # Existing trained heads retain their original label order. Route expanded
    # administrative categories through schema-aware rules instead of silently
    # resizing heads or interpreting new labels with old checkpoints.
    clinical = [item for item in findings if item.category in CLINICAL_CATEGORIES]
    administrative = _resolve_with_rules(turns, [item for item in findings if item.category not in CLINICAL_CATEGORIES])
    if not clinical:
        if not distilbert_checkpoints_available():
            raise _missing_checkpoints()
        return administrative
    bundle, device = _load_distilbert_bundle(str(_checkpoint_dir()))
    from .distilbert import predict_label_ids
    sources = {turn.id: turn for turn in turns}
    texts = []
    ambiguous = set()
    for item in clinical:
        text, speaker = _mention_text(item, sources)
        if not text:
            ambiguous.add(item.id)
        texts.append(
            format_context_text(
                category=item.category,
                value=item.value,
                speaker=speaker or "unknown",
                quote=text,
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
    assessed = [
        replace(
            item,
            assertion="uncertain" if item.id in ambiguous else predicted["assertion"][i],
            timing="unknown" if item.id in ambiguous else predicted["timing"][i],
            subject="unknown" if item.id in ambiguous else predicted["subject"][i],
        )
        for i, item in enumerate(clinical)
    ]
    by_id = {item.id: item for item in assessed + administrative}
    return [by_id[item.id] for item in findings]
