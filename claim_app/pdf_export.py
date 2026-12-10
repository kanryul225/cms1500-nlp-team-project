"""Fill the bundled CMS-1500 template from the current field registry.

Widget names refer to page 1 of `assets/form-cms1500-2.pdf`.
Exports are draft demonstrations, not submission-ready insurance claims.
"""
from datetime import datetime
from pathlib import Path

import pymupdf

from .editor import normalize_field, draft_issues
from .schema import Field

PDF_EXPORT_READY = True
TEMPLATE = Path(__file__).resolve().parent.parent / 'assets/form-cms1500-2.pdf'

# Checkbox option keys used by the editor. PDF on-states are in CHECK_ON.
CHECKS = {
    'insurance_type': {'medicare': (0, 0), 'medicaid': (0, 0), 'tricare': (0, 0),
                       'champva': (0, 0), 'group': (0, 0), 'feca': (0, 0), 'other': (0, 0)},
    'sex': {'m': (0, 0), 'f': (0, 0)},
    'insured_sex': {'m': (0, 0), 'f': (0, 0)},
    'patient_relationship': {'self': (0, 0), 'spouse': (0, 0), 'child': (0, 0), 'other': (0, 0)},
    'employment_related': {'yes': (0, 0), 'no': (0, 0)},
    'auto_accident': {'yes': (0, 0), 'no': (0, 0)},
    'other_accident': {'yes': (0, 0), 'no': (0, 0)},
    'other_health_plan': {'yes': (0, 0), 'no': (0, 0)},
    'outside_lab': {'yes': (0, 0), 'no': (0, 0)},
    'tax_id_type': {'ssn': (0, 0), 'ein': (0, 0)},
    'accept_assignment': {'yes': (0, 0), 'no': (0, 0)},
}
CHECK_WIDGET = {
    'insurance_type': 'insurance_type', 'sex': 'sex', 'insured_sex': 'ins_sex',
    'patient_relationship': 'rel_to_ins', 'employment_related': 'employment',
    'auto_accident': 'pt_auto_accident', 'other_accident': 'other_accident',
    'other_health_plan': 'ins_benefit_plan', 'outside_lab': 'lab',
    'tax_id_type': 'ssn', 'accept_assignment': 'assignment',
}
CHECK_ON = {
    'insurance_type': {'medicare': 'Medicare', 'medicaid': 'Medicaid', 'tricare': 'Tricare',
                       'champva': 'Champva', 'group': 'Group', 'feca': 'Feca', 'other': 'Other'},
    'sex': {'m': 'M', 'f': 'F'}, 'insured_sex': {'m': 'MALE', 'f': 'FEMALE'},
    'patient_relationship': {'self': 'S', 'spouse': 'M', 'child': 'C', 'other': 'O'},
    'employment_related': {'yes': 'YES', 'no': 'NO'}, 'auto_accident': {'yes': 'YES', 'no': 'NO'},
    'other_accident': {'yes': 'YES', 'no': 'NO'}, 'other_health_plan': {'yes': 'YES', 'no': 'NO'},
    'outside_lab': {'yes': 'YES', 'no': 'NO'}, 'tax_id_type': {'ssn': 'SSN', 'ein': 'EIN'},
    'accept_assignment': {'yes': 'YES', 'no': 'NO'},
}
TEXT = {
    'payer_name': 'insurance_name', 'payer_address': 'insurance_address',
    'insured_id': 'insurance_id', 'patient_name': 'pt_name', 'insured_name': 'ins_name',
    'patient_address': 'pt_street', 'patient_city': 'pt_city', 'patient_state': 'pt_state',
    'patient_zip': 'pt_zip', 'insured_address': 'ins_street', 'insured_city': 'ins_city',
    'insured_state': 'ins_state', 'insured_zip': 'ins_zip',
    'other_insured_name': 'other_ins_name', 'other_policy_number': 'other_ins_policy',
    'other_plan_name': 'other_ins_plan_name', 'auto_accident_state': 'accident_place',
    'claim_codes': '50', 'policy_group_number': 'ins_policy',
    'other_claim_qualifier': '57', 'other_claim_id': '58', 'plan_name': 'ins_plan_name',
    'patient_signature': 'pt_signature', 'insured_signature': 'ins_signature',
    'illness_date_qualifier': '73', 'other_date_qualifier': '74',
    'referring_provider_role': '85', 'referring_provider_name': 'ref_physician',
    'referring_provider_id_qualifier': 'physician number 17a1',
    'referring_provider_other_id': 'physician number 17a',
    'referring_provider_npi': 'id_physician', 'additional_claim_info': '96',
    'outside_lab_charge': 'charge', 'icd_indicator': '99icd',
    'resubmission_code': 'medicaid_resub', 'original_reference': 'original_ref',
    'prior_authorization': 'prior_auth', 'tax_id': 'tax_id',
    'patient_account': 'pt_account', 'total_charge': 't_charge', 'amount_paid': 'amt_paid',
    'provider_signature': 'physician_signature', 'facility_name': 'fac_name',
    'facility_address': 'fac_street', 'facility_npi': 'pin1',
    'billing_provider_name': 'doc_name', 'billing_provider_address': 'doc_street',
    'provider_npi': 'pin',
}
DATES = {
    'birth_date': ('birth_mm', 'birth_dd', 'birth_yy', False),
    'insured_birth_date': ('ins_dob_mm', 'ins_dob_dd', 'ins_dob_yy', False),
    'illness_date': ('cur_ill_mm', 'cur_ill_dd', 'cur_ill_yy', False),
    'other_date': ('sim_ill_mm', 'sim_ill_dd', 'sim_ill_yy', False),
    'unable_work_from': ('work_mm_from', 'work_dd_from', 'work_yy_from', False),
    'unable_work_to': ('work_mm_end', 'work_dd_end', 'work_yy_end', False),
    'hospitalization_from': ('hosp_mm_from', 'hosp_dd_from', 'hosp_yy_from', False),
    'hospitalization_to': ('hosp_mm_end', 'hosp_dd_end', 'hosp_yy_end', False),
    'patient_signature_date': 'pt_date', 'provider_signature_date': 'physician_date',
}
PHONES = {
    'patient_phone': ('pt_AreaCode', 'pt_phone'),
    'insured_phone': ('ins_phone area', 'ins_phone'),
    'billing_provider_phone': ('doc_phone area', 'doc_phone'),
}
COMBINED = {
    'payer_city': ('insurance_city_state_zip', ('payer_city', 'payer_state', 'payer_zip')),
    'payer_state': ('insurance_city_state_zip', ('payer_city', 'payer_state', 'payer_zip')),
    'payer_zip': ('insurance_city_state_zip', ('payer_city', 'payer_state', 'payer_zip')),
    'facility_city': ('fac_location', ('facility_city', 'facility_state', 'facility_zip')),
    'facility_state': ('fac_location', ('facility_city', 'facility_state', 'facility_zip')),
    'facility_zip': ('fac_location', ('facility_city', 'facility_state', 'facility_zip')),
    'billing_provider_city': ('doc_location', ('billing_provider_city', 'billing_provider_state', 'billing_provider_zip')),
    'billing_provider_state': ('doc_location', ('billing_provider_city', 'billing_provider_state', 'billing_provider_zip')),
    'billing_provider_zip': ('doc_location', ('billing_provider_city', 'billing_provider_state', 'billing_provider_zip')),
    'facility_id_qualifier': ('grp1', ('facility_id_qualifier', 'facility_other_id')),
    'facility_other_id': ('grp1', ('facility_id_qualifier', 'facility_other_id')),
    'billing_provider_id_qualifier': ('grp', ('billing_provider_id_qualifier', 'billing_provider_other_id')),
    'billing_provider_other_id': ('grp', ('billing_provider_id_qualifier', 'billing_provider_other_id')),
}
SUPPL = ('Suppl', 'Suppla', 'Supplb', 'Supplc', 'Suppld', 'Supple')
for i, slot in enumerate('ABCDEFGHIJKL', 1):
    TEXT['diagnosis_code' if slot == 'A' else f'diagnosis_code_{slot.lower()}'] = f'diagnosis{i}'
for line in range(1, 7):
    suffix = '' if line == 1 else f'_{line}'
    DATES[f'service_date{suffix}'] = (f'sv{line}_mm_from', f'sv{line}_dd_from', f'sv{line}_yy_from', True)
    DATES[f'service_end_date{suffix}'] = (f'sv{line}_mm_end', f'sv{line}_dd_end', f'sv{line}_yy_end', True)
    TEXT.update({
        f'place_of_service{suffix}': f'place{line}', f'emergency{suffix}': f'type{line}',
        f'procedure_code{suffix}': f'cpt{line}', f'modifier_1{suffix}': f'mod{line}',
        f'modifier_2{suffix}': f'mod{line}a', f'modifier_3{suffix}': f'mod{line}b',
        f'modifier_4{suffix}': f'mod{line}c', f'diagnosis_pointer{suffix}': f'diag{line}',
        f'charge{suffix}': f'ch{line}', f'units{suffix}': f'day{line}',
        f'epsdt{suffix}': f'epsdt{line}', f'family_plan{suffix}': f'plan{line}',
        f'rendering_id_qualifier{suffix}': f'emg{line}',
        f'rendering_other_id{suffix}': f'local{line}a', f'rendering_npi{suffix}': f'local{line}',
        f'service_supplemental{suffix}': SUPPL[line - 1],
    })
BOXES = {**TEXT, **DATES, **PHONES, **COMBINED}


def _canonical_check(key, value):
    canonical = value.lower().replace('_', ' ')
    canonical = {'male': 'm', 'female': 'f', 'group health plan': 'group',
                 'feca / black lung': 'feca', 'feca black lung': 'feca'}.get(canonical, canonical)
    if canonical not in CHECKS[key]:
        raise ValueError(f'{key}: choose one of {", ".join(CHECKS[key])}.')
    return canonical


def _ascii(key, value):
    if not value.isascii():
        raise ValueError(f'{key}: the demo PDF supports English / ASCII text only.')
    return value


def _date_parts(key, value, two_digit):
    parsed = datetime.strptime(normalize_field(key, value), '%Y-%m-%d')
    year = parsed.strftime('%y' if two_digit else '%Y')
    return parsed.strftime('%m'), parsed.strftime('%d'), year


def _phone_parts(value):
    digits = ''.join(c for c in value if c.isdigit())
    if len(digits) == 11 and digits.startswith('1'):
        digits = digits[1:]
    return digits[:3], f'{digits[3:6]}-{digits[6:]}'


def _fits(key, value, widget):
    value = _ascii(key, value)
    maxlen = widget.text_maxlen
    if maxlen and len(value) > maxlen:
        raise ValueError(f'{key}: value is too long for the PDF box. Shorten it before exporting.')
    bounds = widget.rect
    font = pymupdf.Font('helv')
    size = widget.text_fontsize or 9
    while size >= 5:
        if font.text_length(value, fontsize=size) <= bounds.width:
            widget.text_fontsize = size
            return value
        size -= .25
    raise ValueError(f'{key}: value is too long for the PDF box. Shorten it before exporting.')


def _assignments(values: dict[str, str]) -> tuple[dict[str, tuple[str, str]], dict[str, str]]:
    text, checks, seen_combined = {}, {}, set()
    for key, value in values.items():
        if key in CHECKS:
            checks[CHECK_WIDGET[key]] = CHECK_ON[key][_canonical_check(key, value)]
        elif key in DATES:
            target = DATES[key]
            if isinstance(target, str):
                parsed = datetime.strptime(normalize_field(key, value), '%Y-%m-%d')
                text[target] = (key, parsed.strftime('%m %d %Y'))
            else:
                mm, dd, yy = _date_parts(key, value, target[3])
                text[target[0]] = (key, mm)
                text[target[1]] = (key, dd)
                text[target[2]] = (key, yy)
        elif key in PHONES:
            area, number = _phone_parts(value)
            text[PHONES[key][0]] = (key, area)
            text[PHONES[key][1]] = (key, number)
        elif key in COMBINED:
            name, parts = COMBINED[key]
            if name in seen_combined:
                continue
            seen_combined.add(name)
            joined = ' '.join(values.get(part, '').strip() for part in parts).strip()
            joined = ' '.join(joined.split())
            if joined:
                text[name] = (key, joined)
        elif key in TEXT:
            if key.startswith('emergency'):
                if value.lower() not in {'yes', 'no'}:
                    raise ValueError(f'{key}: enter Yes or No.')
                value = 'Y' if value.lower() == 'yes' else 'N'
            text[TEXT[key]] = (key, value)
        else:
            raise ValueError(f'No PDF position for {key}.')
    return text, checks


def export_pdf(fields: list[Field]) -> bytes:
    """Return a one-page CMS-1500 draft with current editor values."""
    keys = [f.key for f in fields]
    if len(set(keys)) != len(keys):
        raise ValueError('The draft contains duplicate field keys.')
    normalized = []
    from dataclasses import replace
    for item in fields:
        try:
            normalized.append(replace(item, value=normalize_field(item.key, item.value)))
        except ValueError as exc:
            raise ValueError(f'{item.key}: {exc}') from None
    issues = draft_issues(normalized)
    if issues:
        raise ValueError('; '.join(f'{i.target}: {i.message}' for i in issues))
    values = {item.key: item.value.strip() for item in normalized if item.value.strip()}
    text, checks = _assignments(values)
    with pymupdf.open(TEMPLATE) as document:
        while document.page_count > 1:
            document.delete_page(1)
        page = document[0]
        filled = set()
        for widget in list(page.widgets()):
            name = widget.field_name
            if widget.field_type_string == 'CheckBox' and name in checks:
                if widget.on_state() == checks[name]:
                    widget.field_value = checks[name]
                    widget.update()
                    filled.add(('check', name))
            elif widget.field_type_string == 'Text' and name in text:
                key, value = text[name]
                widget.field_value = _fits(key, value, widget)
                widget.update()
                filled.add(('text', name))
        missing_text = [name for name in text if ('text', name) not in filled]
        missing_checks = [name for name in checks if ('check', name) not in filled]
        if missing_text or missing_checks:
            raise ValueError(f'No PDF position for {", ".join(missing_text + missing_checks)}.')
        document.bake()
        page = document[0]
        page.insert_text((20, 786), 'CLAIMDRAFT / DEMO - FOR REVIEW ONLY', fontsize=8, color=(0.06, .3, .35))
        document.set_metadata({'title': 'CMS-1500 Claim Draft', 'author': 'ClaimDraft NLP Team',
                               'subject': 'Demo draft for review; fillable CMS-1500 template'})
        return document.tobytes(garbage=4, deflate=True)


def render_preview(pdf: bytes) -> bytes:
    """Rasterize exactly the bytes offered by the download button."""
    with pymupdf.open(stream=pdf, filetype='pdf') as document:
        return document[0].get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5)).tobytes('png')
