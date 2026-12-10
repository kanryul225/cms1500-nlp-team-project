"""Implemented evidence gate plus semantic support and assertion conflicts."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import get_args

from .form_fields import DIAGNOSIS_SLOTS, FIELD_DEFINITIONS, SUPPORTED_CATEGORIES
from .schema import Finding, Issue, Turn, Subject

_STOP = {
    "a", "an", "the", "of", "and", "or", "to", "in", "on", "for", "with", "at",
    "by", "from", "is", "are", "was", "were", "be", "been",
}
_VALID_ASSERTION = {"affirmed", "negated", "uncertain"}
_VALID_TIMING = {"current", "historical", "planned", "unknown"}
_VALID_SUBJECT = set(get_args(Subject))


def validate_extraction(turns: list[Turn], findings: list[Finding]) -> list[Issue]:
    """Issues targeting a finding block it from automatic field mapping.

    Literal source checks do not establish semantic entailment. Extend this
    function to detect unsupported interpretation and contradictory facts.
    """
    sources = {turn.id: turn.text for turn in turns}
    counts = Counter(item.id for item in findings)
    issues: list[Issue] = []
    blocked: set[str] = set()
    for item in findings:
        for issue in _finding_issues(item, sources, counts):
            issues.append(issue)
            if issue.kind != "context_missing":
                blocked.add(item.id)
    issues.extend(_conflicting_assertions(findings, blocked))
    return issues


def _quote_in_source(item: Finding, sources: dict[str, str]) -> bool:
    return bool(item.evidence) and all(
        ev.quote.strip() and ev.turn_id in sources and ev.quote in sources[ev.turn_id]
        for ev in item.evidence
    )


def _finding_issues(item: Finding, sources: dict[str, str], counts: Counter) -> list[Issue]:
    issues: list[Issue] = []
    if item.category not in SUPPORTED_CATEGORIES:
        issues.append(Issue(item.id, "unknown_category", "Use a category from the shared form catalog or a clinical category."))
    definitions = [d for d in FIELD_DEFINITIONS if d.category == item.category]
    is_service = bool(definitions and definitions[0].service_line is not None)
    if item.service_line is not None and (type(item.service_line) is not int or item.service_line not in range(1, 7)):
        issues.append(Issue(item.id, "invalid_service_line", "Service line must be an integer from 1 to 6."))
    if item.diagnosis_slot is not None and item.diagnosis_slot not in DIAGNOSIS_SLOTS:
        issues.append(Issue(item.id, "invalid_diagnosis_slot", "Diagnosis slot must be A-L."))
    if definitions and ((not is_service and item.service_line is not None) or
                        (item.category != "diagnosis_code" and item.diagnosis_slot is not None)):
        issues.append(Issue(item.id, "unexpected_association", "This form category does not use the supplied row/slot association."))
    if not item.id or counts[item.id] > 1:
        issues.append(Issue(item.id, "duplicate_id", "Each finding must have a unique, nonempty ID."))
    if not item.value.strip():
        issues.append(Issue(item.id, "empty_value", "The extracted value is empty."))
    if not _quote_in_source(item, sources):
        issues.append(Issue(item.id, "unsupported", "Evidence must be a nonempty quote found in the source turn."))
    elif not issues and not _value_supported(item, sources):
        issues.append(Issue(item.id, "unsupported", "The source evidence does not support the extracted value."))
    for ev in item.evidence:
        if ev.start is not None or ev.end is not None:
            text = sources.get(ev.turn_id, "")
            if (type(ev.start) is not int or type(ev.end) is not int or
                not 0 <= ev.start < ev.end <= len(text) or
                text[ev.start:ev.end].casefold() != item.value.casefold() or
                not any(m.start() <= ev.start and ev.end <= m.end() for m in re.finditer(re.escape(ev.quote), text))):
                issues.append(Issue(item.id, "unsupported", "Entity offsets must identify the extracted value in the original turn."))
    if (
        item.assertion not in _VALID_ASSERTION
        or item.timing not in _VALID_TIMING
        or item.subject not in _VALID_SUBJECT
    ):
        issues.append(Issue(item.id, "context_missing", "Valid assertion, timing, and subject assessments are required."))
    return issues


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _content_tokens(text: str) -> list[str]:
    return [tok for tok in _normalize(text).split() if tok not in _STOP and len(tok) > 1]


def _value_supported(item: Finding, sources: dict[str, str]) -> bool:
    haystack = " ".join(
        _normalize(ev.quote)
        for ev in item.evidence
    )
    value_norm = _normalize(item.value)
    if not value_norm:
        return False
    if re.search(rf"\b{re.escape(value_norm)}\b", haystack):
        return True
    return False



def _conflicting_assertions(findings: list[Finding], blocked: set[str]) -> list[Issue]:
    grouped: dict[tuple, list[Finding]] = defaultdict(list)
    for item in findings:
        if item.id not in blocked and item.value.strip():
            grouped[(item.category, _normalize(item.value), item.subject or "unknown",
                     item.timing, item.service_line, item.diagnosis_slot)].append(item)

    issues: list[Issue] = []
    for members in grouped.values():
        # A question or uncertain differential is not a contradictory claim.
        if {'affirmed', 'negated'} <= {item.assertion for item in members}:
            issues.extend(
                Issue(item.id, "conflict", "Conflicting assertions for the same mention require review.")
                for item in members if item.assertion in {'affirmed', 'negated'}
            )
    return issues

