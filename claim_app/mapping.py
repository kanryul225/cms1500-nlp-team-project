"""Baseline field mapping. This is a small subset, not the full CMS-1500."""
from .schema import Field, Finding, Issue

# Add fields here so the web editor and PDF exporter share the same keys.
FIELD_DEFINITIONS = [
    ("patient_name", "2", "Patient name"),
    ("birth_date", "3", "Birth date"),
    ("sex", "3", "Sex"),
    ("insured_id", "1a", "Insured ID"),
    ("diagnosis_code", "21", "Diagnosis code(s) — reviewed input"),
    ("service_date", "24A", "Date(s) of service"),
    ("procedure_code", "24D", "Procedure code(s) — reviewed input"),
    ("diagnosis_pointer", "24E", "Diagnosis pointer"),
    ("charge", "24F", "Charge"),
    ("provider_npi", "33a", "Provider NPI"),
]


def _current_patient_fact(item: Finding, key: str, blocked_ids: set[str]) -> bool:
    return (
        item.id not in blocked_ids
        and item.category == key
        and item.assertion == "affirmed"
        and item.subject == "patient"
        and item.timing == "current"
    )


def map_to_form(findings: list[Finding], blocked_ids: set[str]) -> tuple[list[Field], list[Issue]]:
    """Map only supported patient facts; keep code candidates separate.

    Diagnosis descriptions do not belong in a diagnosis-code field. Multiple
    different values produce a conflict instead of silently choosing one.
    """
    fields = [Field(key, box, label) for key, box, label in FIELD_DEFINITIONS]
    issues: list[Issue] = []
    for target in fields:
        eligible = [item for item in findings if _current_patient_fact(item, target.key, blocked_ids)]
        values = {item.value for item in eligible}
        if len(values) > 1:
            issues.append(Issue(target.key, "conflict", "Conflicting values require manual review."))
        elif len(values) == 1:
            target.value = next(iter(values))
            target.source_ids = [item.id for item in eligible]
            target.status = "suggested"
    return fields, issues
