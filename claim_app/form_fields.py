"""CMS-1500 (02/12) field catalog, not a payer-specific billing rule engine.

Source: https://www.nucc.org/images/stories/PDF/1500_claim_form_instruction_manual_2025_07-v13.pdf
Reserved boxes 8, 9b, 9c, and 30 are intentionally not editable.
Repeated fields retain the old key for the first slot, with explicit indices
on Finding objects required for service lines and diagnosis slots.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FieldDefinition:
    key: str
    box: str
    label: str
    section: str
    category: str
    kind: str = "text"
    subjects: tuple[str, ...] = ("patient",)
    manual_only: bool = False
    service_line: int | None = None
    diagnosis_slot: str | None = None


RESERVED_BOXES = ("8", "9b", "9c", "30")
DIAGNOSIS_SLOTS = tuple("ABCDEFGHIJKL")
SERVICE_LINES = tuple(range(1, 7))
_definitions: list[FieldDefinition] = []


def _add(key, box, label, section="Patient and insurance", kind="text",
         subjects=("patient",), manual_only=False):
    _definitions.append(FieldDefinition(key, box, label, section, key, kind, subjects, manual_only))


def _address(prefix, box, label, section, subjects, phone=False):
    for suffix, title in [("address", "Street address"), ("city", "City"),
                          ("state", "State"), ("zip", "ZIP code")]:
        _add(f"{prefix}_{suffix}", box, f"{label}: {title}", section, kind=suffix if suffix in {"state", "zip"} else "text", subjects=subjects)
    if phone:
        _add(f"{prefix}_phone", box, f"{label}: Phone", section, kind="phone", subjects=subjects)


_add("payer_name", "Carrier", "Payer name", "Payer", subjects=("insurer",))
_address("payer", "Carrier", "Payer", "Payer", ("insurer",))
_add("insurance_type", "1", "Insurance type", kind="insurance_type", subjects=("patient", "insured"))
_add("insured_id", "1a", "Insured ID", subjects=("patient", "insured"))
_add("patient_name", "2", "Patient name")
_add("birth_date", "3", "Patient birth date", kind="date")
_add("sex", "3", "Patient sex", kind="sex")
_add("insured_name", "4", "Insured name", subjects=("insured",))
_address("patient", "5", "Patient", "Patient and insurance", ("patient",), phone=True)
_add("patient_relationship", "6", "Patient relationship to insured", kind="relationship")
_address("insured", "7", "Insured", "Patient and insurance", ("insured",), phone=True)
_add("other_insured_name", "9", "Other insured name", subjects=("other_insured",))
_add("other_policy_number", "9a", "Other policy/group number", subjects=("other_insured",))
_add("other_plan_name", "9d", "Other insurance plan", subjects=("other_insured",))
for key, box, label in [
    ("employment_related", "10a", "Employment related"),
    ("auto_accident", "10b", "Auto accident related"),
    ("other_accident", "10c", "Other accident related"),
]:
    _add(key, box, label, kind="boolean")
_add("auto_accident_state", "10b", "Auto accident state", kind="state")
_add("claim_codes", "10d", "Claim/condition codes")
_add("policy_group_number", "11", "Policy/group/FECA number", subjects=("patient", "insured"))
_add("insured_birth_date", "11a", "Insured birth date", kind="date", subjects=("insured",))
_add("insured_sex", "11a", "Insured sex", kind="sex", subjects=("insured",))
_add("other_claim_qualifier", "11b", "Other claim ID qualifier")
_add("other_claim_id", "11b", "Other claim ID")
_add("plan_name", "11c", "Insurance plan name", subjects=("patient", "insured"))
_add("other_health_plan", "11d", "Another health benefit plan", kind="boolean")
_add("patient_signature", "12", "Patient/authorized signature", manual_only=True)
_add("patient_signature_date", "12", "Patient signature date", kind="date", manual_only=True)
_add("insured_signature", "13", "Insured/authorized signature", subjects=("insured",), manual_only=True)

for key, box, label, kind, subjects in [
    ("illness_date", "14", "Illness/injury/LMP date", "date", ("patient",)),
    ("illness_date_qualifier", "14", "Illness date qualifier", "text", ("patient",)),
    ("other_date", "15", "Other date", "date", ("patient",)),
    ("other_date_qualifier", "15", "Other date qualifier", "text", ("patient",)),
    ("unable_work_from", "16", "Unable to work: From", "date", ("patient",)),
    ("unable_work_to", "16", "Unable to work: To", "date", ("patient",)),
    ("referring_provider_role", "17", "Referring/ordering/supervising role qualifier", "text", ("provider",)),
    ("referring_provider_name", "17", "Referring/other provider name", "text", ("provider",)),
    ("referring_provider_id_qualifier", "17a", "Other provider ID qualifier", "text", ("provider",)),
    ("referring_provider_other_id", "17a", "Other provider ID", "text", ("provider",)),
    ("referring_provider_npi", "17b", "Referring provider NPI", "npi", ("provider",)),
    ("hospitalization_from", "18", "Hospitalization: From", "date", ("patient",)),
    ("hospitalization_to", "18", "Hospitalization: To", "date", ("patient",)),
    ("additional_claim_info", "19", "Additional claim information", "text", ("patient", "provider")),
    ("outside_lab", "20", "Outside lab", "boolean", ("patient", "provider")),
    ("outside_lab_charge", "20", "Outside lab charge", "money", ("patient", "provider")),
    ("icd_indicator", "21", "ICD indicator", "icd_indicator", ("patient",)),
    ("resubmission_code", "22", "Resubmission code", "text", ("patient", "provider")),
    ("original_reference", "22", "Original claim reference", "text", ("patient", "provider")),
    ("prior_authorization", "23", "Prior authorization number", "text", ("patient", "provider")),
]:
    _add(key, box, label, "Clinical and claim", kind, subjects)

for slot in DIAGNOSIS_SLOTS:
    key = "diagnosis_code" if slot == "A" else f"diagnosis_code_{slot.lower()}"
    _definitions.append(FieldDefinition(key, "21", f"Diagnosis {slot}: Documented code",
                                        "Diagnoses", "diagnosis_code", "code", diagnosis_slot=slot))

_service_columns = [
    ("service_date", "24A", "Service date: From", "date", ("patient",)),
    ("service_end_date", "24A", "Service date: To", "date", ("patient",)),
    ("place_of_service", "24B", "Place of service code", "text", ("patient", "provider")),
    ("emergency", "24C", "Emergency indicator", "boolean", ("patient",)),
    ("procedure_code", "24D", "Documented CPT/HCPCS code", "code", ("patient",)),
    ("modifier_1", "24D", "Modifier 1", "text", ("patient",)),
    ("modifier_2", "24D", "Modifier 2", "text", ("patient",)),
    ("modifier_3", "24D", "Modifier 3", "text", ("patient",)),
    ("modifier_4", "24D", "Modifier 4", "text", ("patient",)),
    ("diagnosis_pointer", "24E", "Diagnosis pointer", "pointer", ("patient",)),
    ("charge", "24F", "Service charge", "money", ("patient", "provider")),
    ("units", "24G", "Days or units", "units", ("patient",)),
    ("epsdt", "24H", "EPSDT indicator/referral information", "text", ("patient",)),
    ("family_plan", "24H", "Family plan indicator", "text", ("patient",)),
    ("rendering_id_qualifier", "24I", "Rendering provider ID qualifier", "text", ("provider",)),
    ("rendering_other_id", "24J", "Rendering provider other ID", "text", ("provider",)),
    ("rendering_npi", "24J", "Rendering provider NPI", "npi", ("provider",)),
    ("service_supplemental", "24 shaded", "Supplemental service information", "text", ("patient", "provider")),
]
for line in SERVICE_LINES:
    for category, box, label, kind, subjects in _service_columns:
        key = category if line == 1 else f"{category}_{line}"
        _definitions.append(FieldDefinition(key, box, f"Line {line}: {label}",
                                            f"Service line {line}", category, kind, subjects,
                                            service_line=line))

for key, box, label, kind in [
    ("tax_id", "25", "Federal tax ID", "text"),
    ("tax_id_type", "25", "Tax ID type", "tax_id_type"),
    ("patient_account", "26", "Patient account number", "text"),
    ("accept_assignment", "27", "Accept assignment", "boolean"),
    ("total_charge", "28", "Total charge", "money"),
    ("amount_paid", "29", "Amount paid", "money"),
]:
    _add(key, box, label, "Billing and providers", kind, ("patient", "provider"))
_add("provider_signature", "31", "Provider/authorized signature and credentials", "Billing and providers", subjects=("provider",), manual_only=True)
_add("provider_signature_date", "31", "Provider signature date", "Billing and providers", "date", ("provider",), True)
_add("facility_name", "32", "Service facility name", "Billing and providers", subjects=("facility",))
_address("facility", "32", "Service facility", "Billing and providers", ("facility",))
_add("facility_npi", "32a", "Service facility NPI", "Billing and providers", "npi", ("facility",))
_add("facility_id_qualifier", "32b", "Facility other ID qualifier", "Billing and providers", subjects=("facility",))
_add("facility_other_id", "32b", "Facility other ID", "Billing and providers", subjects=("facility",))
_add("billing_provider_name", "33", "Billing provider name", "Billing and providers", subjects=("provider",))
_address("billing_provider", "33", "Billing provider", "Billing and providers", ("provider",), phone=True)
_add("provider_npi", "33a", "Billing provider NPI", "Billing and providers", "npi", ("provider",))
_add("billing_provider_id_qualifier", "33b", "Billing provider other ID qualifier", "Billing and providers", subjects=("provider",))
_add("billing_provider_other_id", "33b", "Billing provider other ID", "Billing and providers", subjects=("provider",))

FIELD_DEFINITIONS = tuple(_definitions)
FIELD_BY_KEY = {definition.key: definition for definition in FIELD_DEFINITIONS}
CLINICAL_CATEGORIES = frozenset({"symptom", "diagnosis", "procedure"})
SUPPORTED_CATEGORIES = frozenset(d.category for d in FIELD_DEFINITIONS) | CLINICAL_CATEGORIES
