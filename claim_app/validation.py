"""Implemented evidence gate; TODO D can extend conflict/format checks."""
from collections import Counter
from .schema import Finding, Issue, Turn


def validate_extraction(turns: list[Turn], findings: list[Finding]) -> list[Issue]:
    """Issues targeting a finding block it from automatic field mapping.

    Literal source checks do not establish semantic entailment. Extend this
    function to detect unsupported interpretation and contradictory facts.
    """
    issues: list[Issue] = []
    sources = {turn.id: turn.text for turn in turns}
    counts = Counter(f.id for f in findings)
    for item in findings:
        if not item.id or counts[item.id] > 1:
            issues.append(Issue(item.id, "duplicate_id", "Each finding must have a unique, nonempty ID."))
        if not item.value.strip():
            issues.append(Issue(item.id, "empty_value", "The extracted value is empty."))
        if not item.evidence or any(
            not ev.quote.strip() or ev.turn_id not in sources or ev.quote not in sources[ev.turn_id]
            for ev in item.evidence
        ):
            issues.append(Issue(item.id, "unsupported", "Evidence must be a nonempty quote found in the source turn."))
        if item.assertion not in {"affirmed", "negated", "uncertain"} or item.timing not in {
            "current", "historical", "planned", "unknown"
        } or item.subject not in {"patient", "family", "other", "unknown"}:
            issues.append(Issue(item.id, "context_missing", "Valid assertion, timing, and subject assessments are required."))
    return issues
