"""Human-confirmed field suggestions (deterministic rules, Box 10 / POS
wording, and local code retrieval).

Span fields that BERT NER already labels are not re-extracted here.
Suggestions are never written to the form automatically. The UI applies an
accepted suggestion through editor.apply_edits, the manual-edit path, so it is
recorded as a user entry and remains outside extraction validation.
"""
from dataclasses import dataclass, field

import re

from .code_catalog import suggest_codes
from .context import score_assertion
from .editor import normalize_field
from .schema import CodeCandidate, Finding, PipelineResult, Turn

DIAGNOSIS_SLOT_KEYS = [("A", "diagnosis_code")] + [
    (letter, f"diagnosis_code_{letter.lower()}") for letter in "BCDEFGHIJKL"
]
SERVICE_SUFFIXES = [""] + [f"_{row}" for row in range(2, 7)]
_PLACE_OF_SERVICE = [
    ("telehealth", "02"), ("video visit", "02"), ("emergency", "23"),
    ("urgent care", "20"), ("hospital", "21"), ("home visit", "12"), ("office", "11"),
]
_REFERRING_ROLES = [
    ("DN", re.compile(r"\breferring (?:provider|physician|doctor)\b", re.I)),
    ("DK", re.compile(r"\bordering (?:provider|physician|doctor)\b", re.I)),
    ("DQ", re.compile(r"\bsupervising (?:provider|physician|doctor)\b", re.I)),
]
_DENIAL = r"(?:n(?:o|ot|ever)|did(?:n(?:'?t)?| not)|do(?:n(?:'?t)?| not)|was(?:n(?:'?t)?| not)|were(?:n(?:'?t)?| not)|have(?:n(?:'?t)?| not)|had(?:n(?:'?t)?| not))"
_BOX10 = [
    ("employment_related", "No", re.compile(
        rf"\b{_DENIAL}\b(?:\s+\w+){{0,8}}\s+(?:work[- ]related|related to (?:my )?work|employment[- ]related|a work injury)\b", re.I)),
    ("employment_related", "Yes", re.compile(r"\b(?:work(?:ers)?['’]?\s*comp|work[- ]related|happened at work|related to (?:my )?employment)\b", re.I)),
    ("auto_accident", "No", re.compile(
        rf"\b{_DENIAL}\b(?:\s+\w+){{0,8}}\s+(?:an? )?(?:auto|car|motor vehicle) accident\b", re.I)),
    ("auto_accident", "Yes", re.compile(r"\b(?:auto accident|car accident|motor vehicle accident|mva)\b", re.I)),
    ("other_accident", "No", re.compile(
        rf"\b{_DENIAL}\b(?:\s+\w+){{0,8}}\s+(?:an? )?(?:other|another) accident\b", re.I)),
    ("other_accident", "Yes", re.compile(r"\b(?:other accident|another accident|slip and fall)\b", re.I)),
]
_ACCIDENT_STATE = re.compile(
    r"(?:auto|car|motor vehicle) accident(?:\s+in(?:\s+the\s+state\s+of)?)?\s+([A-Za-z][A-Za-z .]{1,40})", re.I)
_SELF_CONTACT = (
    ("patient_address", "insured_address", "Box 7 street"),
    ("patient_city", "insured_city", "Box 7 city"),
    ("patient_state", "insured_state", "Box 7 state"),
    ("patient_zip", "insured_zip", "Box 7 ZIP"),
    ("patient_phone", "insured_phone", "Box 7 phone"),
)


@dataclass
class Suggestion:
    field_key: str
    value: str
    reason: str
    source: str  # "rule" | "conversation" | "code"
    evidence: str = ""
    # Alternative (value, display label) pairs when several codes are possible.
    options: list[tuple[str, str]] = field(default_factory=list)
    requires_pending: bool = False


def _normalize_name(name: str) -> str:
    return " ".join(re.findall(r"[a-z]+", name.lower()))


def _valid(key: str, value: str) -> str | None:
    try:
        normalized = normalize_field(key, value)
    except ValueError:
        return None
    return normalized or None


def _copy_self_contact(values, add, source, evidence=""):
    for src, dst, label in _SELF_CONTACT:
        if values.get(src):
            add(Suggestion(dst, values[src],
                           f"The patient is the insured, so {label} can match the patient field.",
                           source, evidence))


def _clause_of(text, match) -> str:
    left = max([text.rfind(mark, 0, match.start()) for mark in ".!?;"] + [-1]) + 1
    rights = [text.find(mark, match.end()) for mark in ".!?;"]
    right = min((i for i in rights if i != -1), default=len(text))
    return text[left:right].strip()


def _box10_answer(key: str, answer: str, clause: str, speaker: str) -> str | None:
    """Keep regex candidates; let assertion flip or drop a Yes."""
    assertion = score_assertion(clause, category=key, value=answer, speaker=speaker)
    if answer == "Yes":
        if assertion == "negated":
            return "No"
        if assertion != "affirmed":
            return None
    return answer


def build_suggestions(
    result: PipelineResult, rejected_fields: set[str] | None = None
) -> tuple[list[Suggestion], list[CodeCandidate]]:
    """Pure computation from the current draft; safe to rebuild on every edit."""
    values = {f.key: f.value.strip() for f in result.fields}
    suggestions: list[Suggestion] = []
    taken: set[str] = set()

    def add(suggestion: Suggestion) -> bool:
        key = suggestion.field_key
        if key not in values or values[key] or key in taken or (rejected_fields and key in rejected_fields):
            return False
        taken.add(key)
        suggestions.append(suggestion)
        return True

    clinical = _eligible_clinical(result.findings)
    _rule_suggestions(values, add, bool(clinical["diagnosis"]))
    _conversation_suggestions(result.turns, values, taken, add)
    _service_date_suggestions(result.findings, values, taken, add)
    proposed = {**values, **{s.field_key: s.value for s in suggestions}}
    candidates = _code_suggestions(clinical, proposed, taken, add)
    _pointer_suggestions(values, add)

    # Preview suggestions that become available when the current ones are accepted.
    proposed = {**values, **{s.field_key: s.value for s in suggestions}}
    previous_count = len(suggestions)
    _rule_suggestions(proposed, add, bool(clinical["diagnosis"]))
    _conversation_suggestions(result.turns, proposed, taken, add)
    _pointer_suggestions(proposed, add)
    for suggestion in suggestions[previous_count:]:
        suggestion.requires_pending = True
    return suggestions, candidates


def _rule_suggestions(values, add, has_diagnosis_findings: bool) -> None:
    diagnosis_present = any(values[key] for _, key in DIAGNOSIS_SLOT_KEYS)
    if diagnosis_present or has_diagnosis_findings:
        add(Suggestion("icd_indicator", "0",
                       "ICD-10 is the current diagnosis code set; Box 21 almost always uses indicator 0.",
                       "rule"))
    if values.get("illness_date"):
        add(Suggestion("illness_date_qualifier", "431",
                       "Qualifier 431 marks the Box 14 date as the onset of the current illness or symptom.",
                       "rule"))
    for suffix in SERVICE_SUFFIXES:
        if values.get(f"procedure_code{suffix}") or values.get(f"service_date{suffix}"):
            add(Suggestion(f"units{suffix}", "1",
                           "Service lines usually bill one unit unless the conversation states a quantity.",
                           "rule"))
        start = values.get(f"service_date{suffix}")
        if start and not values.get(f"service_end_date{suffix}"):
            add(Suggestion(f"service_end_date{suffix}", start,
                           "A single-day visit uses the same from and to dates in Box 24A.",
                           "rule"))
    patient = _normalize_name(values.get("patient_name", ""))
    if patient and patient == _normalize_name(values.get("insured_name", "")):
        add(Suggestion("patient_relationship", "Self",
                       "The insured name matches the patient name, so the Box 6 relationship is likely Self.",
                       "rule"))
        if values.get("sex"):
            add(Suggestion("insured_sex", values["sex"],
                           "The patient is the insured, so Box 11a sex matches the patient's sex.",
                           "rule"))
        if values.get("birth_date"):
            add(Suggestion("insured_birth_date", values["birth_date"],
                           "The patient is the insured, so Box 11a birth date matches the patient's birth date.",
                           "rule"))
        _copy_self_contact(values, add, "rule")
    payer = values.get("payer_name", "")
    if payer:
        program = _valid("insurance_type", payer)
        if program:
            add(Suggestion("insurance_type", program,
                           f'The payer name is "{payer}", which is a Box 1 insurance type.',
                           "rule"))
    tax_id = values.get("tax_id", "")
    if re.fullmatch(r"\d{2}-\d{7}", tax_id):
        add(Suggestion("tax_id_type", "EIN", "The Box 25 number is formatted like an employer EIN.", "rule"))
    elif re.fullmatch(r"\d{3}-\d{2}-\d{4}", tax_id):
        add(Suggestion("tax_id_type", "SSN", "The Box 25 number is formatted like an SSN.", "rule"))


def _conversation_suggestions(turns: list[Turn], values, taken, add) -> None:
    place_done = False
    for turn in turns:
        lower = turn.text.lower()
        if "i am the insured" in lower or "i am the policyholder" in lower:
            if values.get("patient_name"):
                add(Suggestion("insured_name", values["patient_name"],
                               "The patient said they are the insured, so Box 4 can use the patient name.",
                               "conversation", turn.text))
                add(Suggestion("patient_relationship", "Self",
                               "The patient said they are the insured, so the Box 6 relationship is Self.",
                               "conversation", turn.text))
            if values.get("sex"):
                add(Suggestion("insured_sex", values["sex"],
                               "The patient is the insured, so Box 11a sex matches the patient's sex.",
                               "conversation", turn.text))
            if values.get("birth_date"):
                add(Suggestion("insured_birth_date", values["birth_date"],
                               "The patient is the insured, so Box 11a birth date matches the patient's birth date.",
                               "conversation", turn.text))
            _copy_self_contact(values, add, "conversation", turn.text)
        for code, pattern in _REFERRING_ROLES:
            if pattern.search(turn.text):
                add(Suggestion("referring_provider_role", code,
                               f"Qualifier {code} marks Box 17 as the mentioned referring, ordering, or supervising provider.",
                               "conversation", turn.text))
                break
        auto_yes = False
        for key, answer, pattern in _BOX10:
            match = pattern.search(turn.text)
            if not match or values[key] or key in taken:
                continue
            decided = _box10_answer(key, answer, _clause_of(turn.text, match), turn.speaker)
            if not decided:
                continue
            label = {"employment_related": "employment (10a)", "auto_accident": "auto accident (10b)",
                     "other_accident": "other accident (10c)"}[key]
            if add(Suggestion(key, decided,
                              f"Box 10 {label} looks like {decided} from this wording. Confirm before using it.",
                              "conversation", turn.text)):
                auto_yes = auto_yes or (key == "auto_accident" and decided == "Yes")
        if auto_yes:
            state = _ACCIDENT_STATE.search(turn.text)
            if state:
                normalized = _valid("auto_accident_state", state.group(1).strip(" .,;"))
                if normalized:
                    add(Suggestion("auto_accident_state", normalized,
                                   "A state was mentioned with the auto accident (Box 10b).",
                                   "conversation", turn.text))
        if not place_done:
            for keyword, code in _PLACE_OF_SERVICE:
                if keyword in lower:
                    for suffix in SERVICE_SUFFIXES:
                        if ((values[f"procedure_code{suffix}"] or values[f"service_date{suffix}"])
                                and not values[f"place_of_service{suffix}"]):
                            place_done = add(Suggestion(
                                f"place_of_service{suffix}", code,
                                f'The visit sounds like "{keyword}", which is place-of-service code {code}.',
                                "conversation", turn.text)) or place_done
                    break
        if "emergency" in lower:
            if score_assertion(turn.text, category="emergency", value="Yes",
                               speaker=turn.speaker) == "affirmed":
                for suffix in SERVICE_SUFFIXES:
                    if ((values[f"procedure_code{suffix}"] or values[f"service_date{suffix}"])
                            and not values[f"emergency{suffix}"]):
                        add(Suggestion(f"emergency{suffix}", "Yes",
                                       "The conversation mentions an emergency visit, so the Box 24C "
                                       "emergency indicator likely applies.",
                                       "conversation", turn.text))


def _service_date_suggestions(findings: list[Finding], values, taken, add) -> None:
    """Box 24A: dates the mapper refused to place without an explicit row."""
    used_dates = {values[f"service_date{suffix}"] for suffix in SERVICE_SUFFIXES}
    free_rows = iter(f"service_date{suffix}" for suffix in SERVICE_SUFFIXES
                     if not values[f"service_date{suffix}"] and f"service_date{suffix}" not in taken)
    for finding in findings:
        if (finding.category != "service_date" or finding.service_line is not None
                or finding.assertion != "affirmed" or finding.timing not in {"current", "historical"}
                or finding.subject not in {"patient", "unknown"}):
            continue
        normalized = _valid("service_date", finding.value)
        if not normalized or normalized in used_dates:
            continue
        row = next(free_rows, None)
        if row is None:
            break
        used_dates.add(normalized)
        if add(Suggestion(row, normalized,
                          "A visit or service date was mentioned without a clear service row, so it was "
                          "not filled automatically. Confirm it belongs on this service line (Box 24A).",
                          "conversation", finding.evidence[0].quote if finding.evidence else "")):
            suffix = row[len("service_date"):]
            add(Suggestion(f"service_end_date{suffix}", normalized,
                           "A single-day visit uses the same from and to dates in Box 24A.",
                           "rule", finding.evidence[0].quote if finding.evidence else ""))


def _eligible_clinical(findings: list[Finding]) -> dict[str, list[Finding]]:
    eligible = {"diagnosis": [], "procedure": []}
    seen = set()
    for finding in findings:
        group = "diagnosis" if finding.category in {"diagnosis", "symptom"} else (
            "procedure" if finding.category == "procedure" else None)
        if (group and finding.assertion == "affirmed" and finding.subject == "patient"
                and finding.timing in {"current", "historical"}):
            dedupe = (group, " ".join(finding.value.lower().split()))
            if dedupe not in seen:
                seen.add(dedupe)
                eligible[group].append(finding)
    return eligible


def _code_suggestions(clinical, values, taken, add) -> list[CodeCandidate]:
    candidates: list[CodeCandidate] = []
    used_dx = {values[key] for _, key in DIAGNOSIS_SLOT_KEYS if values[key]}
    free_slots = iter(key for _, key in DIAGNOSIS_SLOT_KEYS if not values[key] and key not in taken)
    for finding in clinical["diagnosis"]:
        entries = [e for e in suggest_codes(finding.value, "ICD-10-CM")
                   if _valid("diagnosis_code", e.code)]
        if not entries or any(e.code in used_dx for e in entries):
            continue
        slot = next(free_slots, None)
        if slot is None:
            break
        quote = finding.evidence[0].quote if finding.evidence else ""
        if add(Suggestion(slot, entries[0].code,
                          f'Possible ICD-10-CM codes for "{finding.value}" (Box 21). These are local demo '
                          "candidates; a certified coder must confirm the final code.",
                          "code", quote,
                          [(e.code, f"{e.code} — {e.description}") for e in entries])):
            used_dx.add(entries[0].code)
            candidates.extend(CodeCandidate(finding.id, "ICD-10-CM", e.code, e.description,
                                            e.version, e.reference) for e in entries)
    used_px = {values[f"procedure_code{suffix}"] for suffix in SERVICE_SUFFIXES if values[f"procedure_code{suffix}"]}
    free_lines = iter(f"procedure_code{suffix}" for suffix in SERVICE_SUFFIXES
                      if not values[f"procedure_code{suffix}"] and f"procedure_code{suffix}" not in taken)
    for finding in clinical["procedure"]:
        entries = [e for e in suggest_codes(finding.value, "HCPCS")
                   if _valid("procedure_code", e.code)]
        if not entries or any(e.code in used_px for e in entries):
            continue
        line = next(free_lines, None)
        if line is None:
            break
        quote = finding.evidence[0].quote if finding.evidence else ""
        if add(Suggestion(line, entries[0].code,
                          f'Possible HCPCS codes for "{finding.value}" (Box 24D). CPT codes are not shipped '
                          "locally, so many procedures have no candidates; a certified coder must confirm.",
                          "code", quote,
                          [(e.code, f"{e.code} — {e.description}") for e in entries])):
            used_px.add(entries[0].code)
            candidates.extend(CodeCandidate(finding.id, "HCPCS", e.code, e.description,
                                            e.version, e.reference) for e in entries)
    return candidates


def _pointer_suggestions(values, add) -> None:
    letters = "".join(letter for letter, key in DIAGNOSIS_SLOT_KEYS if values[key])[:4]
    if not letters:
        return
    for suffix in SERVICE_SUFFIXES:
        if values[f"procedure_code{suffix}"] and not values[f"diagnosis_pointer{suffix}"]:
            add(Suggestion(f"diagnosis_pointer{suffix}", letters,
                           "This points the service line at the filled diagnosis slots. Remove any letters "
                           "that do not justify this specific service.",
                           "rule"))
