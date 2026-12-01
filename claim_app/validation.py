"""Implemented evidence gate plus semantic support and assertion conflicts."""
from __future__ import annotations

import re
from collections import Counter, defaultdict

from .schema import Finding, Issue, Turn

_STOP = {
    "a", "an", "the", "of", "and", "or", "to", "in", "on", "for", "with", "at",
    "by", "from", "is", "are", "was", "were", "be", "been",
}
_VALID_ASSERTION = {"affirmed", "negated", "uncertain"}
_VALID_TIMING = {"current", "historical", "planned", "unknown"}
_VALID_SUBJECT = {"patient", "family", "other", "unknown"}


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
    if not item.id or counts[item.id] > 1:
        issues.append(Issue(item.id, "duplicate_id", "Each finding must have a unique, nonempty ID."))
    if not item.value.strip():
        issues.append(Issue(item.id, "empty_value", "The extracted value is empty."))
    if not _quote_in_source(item, sources):
        issues.append(Issue(item.id, "unsupported", "Evidence must be a nonempty quote found in the source turn."))
    elif not issues and not _value_supported(item, sources):
        issues.append(Issue(item.id, "unsupported", "The source evidence does not support the extracted value."))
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
        _normalize(ev.quote) + " " + _normalize(sources.get(ev.turn_id, ""))
        for ev in item.evidence
    )
    value_norm = _normalize(item.value)
    if not value_norm:
        return False
    if value_norm in haystack:
        return True
    tokens = _content_tokens(item.value)
    return bool(tokens) and all(re.search(rf"\b{re.escape(tok)}\b", haystack) for tok in tokens)


def _conflicting_assertions(findings: list[Finding], blocked: set[str]) -> list[Issue]:
    grouped: dict[tuple[str, str, str], list[Finding]] = defaultdict(list)
    for item in findings:
        if item.id not in blocked and item.value.strip():
            grouped[(item.category, _normalize(item.value), item.subject or "unknown")].append(item)

    issues: list[Issue] = []
    for members in grouped.values():
        if len({item.assertion for item in members if item.assertion}) > 1:
            issues.extend(
                Issue(item.id, "conflict", "Conflicting assertions for the same mention require review.")
                for item in members
            )
    return issues

