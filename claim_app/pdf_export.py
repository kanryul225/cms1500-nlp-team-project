"""Render the complete field registry onto the official CMS-1500 sample.

Coordinates use PDF points from the top left of page 1 of the CMS sample.
The source SAMPLE watermark is deliberately retained. This is a draft export.
"""
from pathlib import Path

import pymupdf

from .form_fields import FIELD_BY_KEY
from .editor import normalize_field, draft_issues
from .schema import Field

PDF_EXPORT_READY = True
TEMPLATE = Path(__file__).resolve().parent.parent / 'assets/cms1500-official-sample.pdf'
# (left, top, right, bottom), inside the printed entry area, below labels.
BOXES = {
    'payer_name': (416, 65, 626, 77), 'payer_address': (416, 79, 626, 91),
    'payer_city': (416, 93, 535, 105), 'payer_state': (540, 93, 563, 105),
    'payer_zip': (568, 93, 626, 105),
    'insured_id': (414, 143, 626, 155),
    'patient_name': (63, 167, 265, 179), 'birth_date': (276, 167, 340, 179),
    'insured_name': (414, 167, 626, 179),
    'patient_address': (63, 191, 265, 203), 'patient_city': (63, 215, 238, 227),
    'patient_state': (242, 215, 265, 227), 'patient_zip': (63, 239, 151, 251),
    'patient_phone': (155, 239, 265, 251),
    'insured_address': (414, 191, 626, 203), 'insured_city': (414, 215, 579, 227),
    'insured_state': (584, 215, 626, 227), 'insured_zip': (414, 239, 502, 251),
    'insured_phone': (507, 239, 626, 251),
    'other_insured_name': (63, 263, 265, 275),
    'other_policy_number': (63, 287, 265, 299), 'other_plan_name': (63, 359, 265, 371),
    'auto_accident_state': (377, 311, 399, 323), 'claim_codes': (270, 359, 408, 371),
    'policy_group_number': (414, 263, 626, 275), 'insured_birth_date': (440, 287, 515, 299),
    'other_claim_qualifier': (414, 311, 435, 323), 'other_claim_id': (439, 311, 626, 323),
    'plan_name': (414, 335, 626, 347),
    'patient_signature': (96, 407, 287, 419), 'patient_signature_date': (318, 407, 408, 419),
    'insured_signature': (449, 407, 626, 419),
    'illness_date': (64, 433, 143, 443), 'illness_date_qualifier': (174, 433, 199, 443),
    'other_date_qualifier': (252, 433, 272, 443), 'other_date': (276, 433, 359, 443),
    'unable_work_from': (440, 433, 517, 443), 'unable_work_to': (548, 433, 626, 443),
    'referring_provider_role': (63, 455, 79, 467), 'referring_provider_name': (81, 455, 250, 467),
    'referring_provider_id_qualifier': (285, 445, 307, 455),
    'referring_provider_other_id': (310, 445, 409, 455),
    'referring_provider_npi': (285, 457, 409, 467),
    'hospitalization_from': (440, 457, 517, 467), 'hospitalization_to': (548, 457, 626, 467),
    'additional_claim_info': (63, 479, 409, 491), 'outside_lab_charge': (535, 479, 626, 491),
    'icd_indicator': (355, 496, 368, 506),
    'resubmission_code': (414, 503, 490, 515), 'original_reference': (496, 503, 626, 515),
    'prior_authorization': (414, 527, 626, 539),
    'tax_id': (63, 719, 170, 731), 'patient_account': (220, 719, 321, 731),
    'total_charge': (420, 719, 490, 731), 'amount_paid': (502, 719, 558, 731),
    'provider_signature': (63, 758, 212, 770), 'provider_signature_date': (175, 774, 212, 789),
    'facility_name': (220, 746, 409, 757), 'facility_address': (220, 758, 409, 769),
    'facility_city': (220, 770, 315, 779), 'facility_state': (319, 770, 339, 779),
    'facility_zip': (344, 770, 409, 779),
    'facility_npi': (230, 782, 298, 791), 'facility_id_qualifier': (303, 782, 317, 791),
    'facility_other_id': (320, 782, 409, 791),
    'billing_provider_name': (414, 746, 626, 757), 'billing_provider_address': (414, 758, 626, 769),
    'billing_provider_city': (414, 770, 513, 779), 'billing_provider_state': (517, 770, 539, 779),
    'billing_provider_zip': (544, 770, 626, 779), 'billing_provider_phone': (543, 733, 626, 744),
    'provider_npi': (425, 782, 491, 791), 'billing_provider_id_qualifier': (496, 782, 510, 791),
    'billing_provider_other_id': (514, 782, 626, 791),
}
# Checkbox coordinates refer to centers; only explicit recognized values are marked.
CHECKS = {
    'insurance_type': {'medicare': (66,150), 'medicaid': (115,150), 'tricare': (165,150),
                       'champva': (230,150), 'group': (281,150), 'feca': (338,150), 'other': (382,150)},
    'sex': {'m': (360,173), 'f': (396,173)},
    'insured_sex': {'m': (547,293), 'f': (597,293)},
    'patient_relationship': {'self': (295,198), 'spouse': (332,198), 'child': (361,198), 'other': (396,198)},
    'employment_related': {'yes': (310,293), 'no': (353,293)},
    'auto_accident': {'yes': (310,317), 'no': (353,317)},
    'other_accident': {'yes': (310,341), 'no': (353,341)},
    'other_health_plan': {'yes': (433,365), 'no': (469,365)},
    'outside_lab': {'yes': (433,485), 'no': (469,485)},
    'tax_id_type': {'ssn': (181,725), 'ein': (196,725)},
    'accept_assignment': {'yes': (332,725), 'no': (368,725)},
}
for i, slot in enumerate('ABCDEFGHIJKL'):
    row, col = divmod(i, 4)
    key = 'diagnosis_code' if i == 0 else f'diagnosis_code_{slot.lower()}'
    x = (75, 169, 263, 357)[col]
    BOXES[key] = (x, 507 + row * 12, x + 51, 517 + row * 12)

SERVICE_X = {
    'service_date': (63, 121), 'service_end_date': (125, 185), 'place_of_service': (189, 208),
    'emergency': (212, 230), 'procedure_code': (234, 282), 'modifier_1': (285, 306),
    'modifier_2': (308, 328), 'modifier_3': (330, 350), 'modifier_4': (352, 372),
    'diagnosis_pointer': (376, 409), 'charge': (414, 473), 'units': (477, 502),
    'epsdt': (506, 510), 'family_plan': (512, 518), 'rendering_id_qualifier': (521, 538),
    'rendering_other_id': (542, 626), 'rendering_npi': (542, 626), 'service_supplemental': (63, 518),
}
for line in range(1, 7):
    top = 564 + (line - 1) * 24
    for category, (left, right) in SERVICE_X.items():
        shaded = category in {'rendering_other_id', 'rendering_id_qualifier', 'service_supplemental'}
        key = category if line == 1 else f'{category}_{line}'
        BOXES[key] = (left, top + (1 if shaded else 13), right, top + (11 if shaded else 23))


def _write(page, key, value, rect):
    """Shrink to fit; reject oversized/unsupported values instead of losing text."""
    value = ' '.join(value.split())
    if not value.isascii():
        raise ValueError(f'{key}: the demo PDF supports English / ASCII text only.')
    if FIELD_BY_KEY[key].kind == 'date':
        from datetime import datetime
        parsed = datetime.strptime(normalize_field(key, value), '%Y-%m-%d')
        value = parsed.strftime('%m %d %y' if key.startswith(('service_date', 'service_end_date')) else '%m %d %Y')
    bounds = pymupdf.Rect(rect)
    font = pymupdf.Font('hebo')
    size = min(9, (bounds.height - 1) / 1.15)
    while size >= 5:
        if font.text_length(value, fontsize=size) <= bounds.width:
            page.insert_text((bounds.x0, bounds.y0 + size), value, fontsize=size,
                             fontname='hebo', color=(0.06, 0.16, 0.24))
            return
        size -= .25
    raise ValueError(f'{key}: value is too long for the PDF box. Shorten it before exporting.')


def export_pdf(fields: list[Field]) -> bytes:
    """Return one-page, watermarked CMS-1500 draft with current editor values."""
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
    with pymupdf.open(TEMPLATE) as template, pymupdf.open() as document:
        document.insert_pdf(template, from_page=0, to_page=0)
        page = document[0]
        page.insert_text((60, 45), 'CLAIMDRAFT / DEMO - FOR REVIEW ONLY', fontsize=9, color=(0.06,.3,.35))
        for item in normalized:
            value = item.value.strip()
            if not value:
                continue
            if item.key in CHECKS:
                canonical = value.lower().replace('_', ' ')
                canonical = {'male': 'm', 'female': 'f', 'group health plan': 'group',
                             'feca / black lung': 'feca', 'feca black lung': 'feca'}.get(canonical, canonical)
                if canonical not in CHECKS[item.key]:
                    raise ValueError(f'{item.key}: choose one of {", ".join(CHECKS[item.key])}.')
                x, y = CHECKS[item.key][canonical]
                page.insert_text((x-3, y+3), 'X', fontsize=10, fontname='hebo')
            elif item.key in BOXES:
                if item.key.startswith('emergency'):
                    if value.lower() not in {'yes', 'no'}:
                        raise ValueError(f'{item.key}: enter Yes or No.')
                    value = 'Y' if value.lower() == 'yes' else 'N'
                _write(page, item.key, value, BOXES[item.key])
            else:
                raise ValueError(f'No PDF position for {item.key}.')
        document.set_metadata({'title': 'CMS-1500 Claim Draft', 'author': 'ClaimDraft NLP Team',
                               'subject': 'Demo draft for review; official CMS sample template'})
        return document.tobytes(garbage=4, deflate=True)


def render_preview(pdf: bytes) -> bytes:
    """Rasterize exactly the bytes offered by the download button."""
    with pymupdf.open(stream=pdf, filetype='pdf') as document:
        return document[0].get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5)).tobytes('png')
