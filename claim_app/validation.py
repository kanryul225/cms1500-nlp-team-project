"""Implemented evidence gate; TODO D can extend conflict/format checks."""
from collections import Counter
from typing import get_args
from .form_fields import DIAGNOSIS_SLOTS, FIELD_DEFINITIONS, SUPPORTED_CATEGORIES
from .schema import Finding, Issue, Turn, Subject


def validate_extraction(turns: list[Turn], findings: list[Finding]) -> list[Issue]:
    """Issues targeting a finding block it from automatic field mapping.

    Literal source checks do not establish semantic entailment. Extend this
    function to detect unsupported interpretation and contradictory facts.
    """
    issues: list[Issue] = []
    sources = {turn.id: turn.text for turn in turns}
    counts = Counter(f.id for f in findings)
    for item in findings:
        if item.category not in SUPPORTED_CATEGORIES:
            issues.append(Issue(item.id, "unknown_category", "Use a category from the shared form catalog or a clinical category."))
        definitions = [d for d in FIELD_DEFINITIONS if d.category == item.category]
        is_service = bool(definitions and definitions[0].service_line is not None)
        is_diagnosis_code = item.category == "diagnosis_code"
        if item.service_line is not None and (type(item.service_line) is not int or item.service_line not in range(1, 7)):
            issues.append(Issue(item.id, "invalid_service_line", "Service line must be an integer from 1 to 6."))
        if item.diagnosis_slot is not None and item.diagnosis_slot not in DIAGNOSIS_SLOTS:
            issues.append(Issue(item.id, "invalid_diagnosis_slot", "Diagnosis slot must be A-L."))
        if definitions and ((not is_service and item.service_line is not None) or
                            (not is_diagnosis_code and item.diagnosis_slot is not None)):
            issues.append(Issue(item.id, "unexpected_association", "This form category does not use the supplied row/slot association."))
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
        } or item.subject not in get_args(Subject):
            issues.append(Issue(item.id, "context_missing", "Valid assertion, timing, and subject assessments are required."))
    return issues
