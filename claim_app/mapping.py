"""Map supported, contextualized findings into the full CMS-1500 catalog."""
from .form_fields import CLINICAL_CATEGORIES, FIELD_DEFINITIONS
from .editor import normalize_field
from .schema import Field, Finding, Issue


def map_to_form(findings: list[Finding], blocked_ids: set[str]) -> tuple[list[Field], list[Issue]]:
    """Consume validated findings. Absent facts stay blank, including Yes/No.

    This is not semantic entailment verification, official code validation,
    signature authorization, or complete payer-specific claim validation.
    """
    fields = [Field(d.key, d.box, d.label, section=d.section, manual_only=d.manual_only,
                    service_line=d.service_line, diagnosis_slot=d.diagnosis_slot)
              for d in FIELD_DEFINITIONS]
    by_key = {f.key: f for f in fields}
    issues: list[Issue] = []
    candidates: dict[str, list[tuple[str, str]]] = {}
    invalid_targets = set()
    for finding in findings:
        if finding.id in blocked_ids or finding.category in CLINICAL_CATEGORIES:
            continue
        definitions = [d for d in FIELD_DEFINITIONS if d.category == finding.category]
        if not definitions:
            issues.append(Issue(finding.id, "unknown_category", "The category is not in the form catalog."))
            continue
        if definitions[0].service_line is not None:
            if type(finding.service_line) is not int or finding.service_line not in range(1, 7):
                issues.append(Issue(finding.id, "association_missing", "Specify service_line 1-6; the mapper will not guess a service row."))
                continue
            definitions = [d for d in definitions if d.service_line == finding.service_line]
        if definitions[0].diagnosis_slot is not None:
            if finding.diagnosis_slot not in tuple("ABCDEFGHIJKL"):
                issues.append(Issue(finding.id, "association_missing", "Specify diagnosis_slot A-L; the mapper will not guess a diagnosis slot."))
                continue
            definitions = [d for d in definitions if d.diagnosis_slot == finding.diagnosis_slot]
        definition = definitions[0]
        target = by_key[definition.key]

        def review(kind, message):
            target.status = "review_required"
            target.source_ids.append(finding.id)
            issues.append(Issue(target.key, kind, message))

        if definition.manual_only:
            review("manual_only", "Signatures and authorization records cannot be populated from transcript findings.")
            continue
        if finding.subject not in definition.subjects:
            issues.append(Issue(finding.id, "subject_mismatch", "This finding belongs to another person or organization and was excluded from the field."))
            continue
        current_details = definition.key.startswith(('patient_address', 'patient_city', 'patient_state', 'patient_zip', 'patient_phone', 'facility_'))
        if finding.timing == 'historical' and current_details:
            issues.append(Issue(finding.id, 'historical_detail', 'A previous address or facility was excluded from the current claim details.'))
            continue
        if finding.timing not in {"current", "historical"}:
            review("context_review", "Planned or unresolved information requires review before mapping.")
            continue
        if finding.assertion == 'negated' and definition.kind != 'boolean':
            issues.append(Issue(finding.id, 'negated_detail', 'This value was explicitly rejected or corrected and was excluded.'))
            continue
        try:
            value = normalize_field(definition.key, finding.value)
        except ValueError as exc:
            invalid_targets.add(target.key)
            target.source_ids.append(finding.id)
            issues.append(Issue(finding.id, 'invalid_format', str(exc)))
            continue
        explicit_negative = definition.kind == "boolean" and value == "No" and finding.assertion == "negated"
        if finding.assertion != "affirmed" and not explicit_negative:
            review("context_review", "Only affirmed facts or explicit negative Yes/No answers may populate this field.")
            continue
        if definition.kind == "code" and not any(
            finding.value.strip().casefold() in ev.quote.casefold() for ev in finding.evidence
        ):
            review("unsupported_code", "A billing code must itself be documented; a clinical description is not a code source.")
            continue
        candidates.setdefault(target.key, []).append((finding.id, value))

    for key, entries in candidates.items():
        target = by_key[key]
        target.source_ids = list(dict.fromkeys(target.source_ids + [id_ for id_, _ in entries]))
        values = {value for _, value in entries}
        if len(values) > 1:
            target.status = "review_required"
            issues.append(Issue(key, "conflict", "Conflicting values require manual review."))
        elif target.status != "review_required":
            target.value = next(iter(values))
            target.status = "suggested"

    for key in invalid_targets - candidates.keys():
        by_key[key].status = 'review_required'

    populated_slots = {f.diagnosis_slot for f in fields if f.diagnosis_slot and f.value}
    for definition in FIELD_DEFINITIONS:
        target = by_key[definition.key]
        if definition.kind == "pointer" and target.value and any(slot not in populated_slots for slot in target.value):
            target.value = ""
            target.status = "review_required"
            issues.append(Issue(target.key, "unresolved_pointer", "The pointer refers to a diagnosis slot without a supported code."))
    return fields, issues
