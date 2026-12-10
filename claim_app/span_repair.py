"""Source-bound repairs for structured spans, alongside learned BERT extraction.

This layer never supplies an unstated value, merges dates across turns, or
changes clinical meaning. Boundary cleanup removes stray trailing punctuation
and conjunctions. Every repaired value keeps exact source offsets.
"""
from dataclasses import replace
import re

from .dates import DATE_PATTERN, DATE_RE
from .form_fields import FIELD_DEFINITIONS
from .person_context import accident_location_span, retarget_category
from .schema import Evidence, Finding, Turn

_DATE_CATEGORIES = {d.category for d in FIELD_DEFINITIONS if d.kind == 'date'}
_LEADING_LABELS = {
    'patient_address': r'(?i)^(?:for correspondence,?\s*)?(?:use\s+)?(?:street(?: address)?\s*:?\s+)',
    'patient_city': r'(?i)^city\s*:?\s+',
    'patient_state': r'(?i)^state\s*:?\s+',
    'patient_zip': r'(?i)^(?:zip(?: code)?|postal code)\s*:?\s+',
}
_BIRTH = re.compile(rf"\b(?P<cue>(?:(?:the\s+)?(?:patient|insured)(?:'s)?\s+|my\s+)?(?:birth\s*(?:date|day)|date of birth|DOB)|(?:I\s+was\s+)?born)\s*(?:is\s+|of\s+|on\s+|:\s*)?(?P<date>{DATE_PATTERN})(?![\w/\d-])", re.I)
_PHONE_PATTERN = r'\+?1?[\s.-]?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}'
_PHONE_FIELDS = frozenset({'patient_phone', 'insured_phone'})
_PHONE_SPAN = re.compile(_PHONE_PATTERN)
_PHONE = re.compile(
    rf"\b(?P<cue>(?:(?:the\s+)?(?:patient|insured|insurer|insurance)(?:'s)?\s+|my\s+)?(?:phone|telephone|cell|mobile)(?:\s+number)?)\s*(?:is|was|:)?\s*(?P<phone>{_PHONE_PATTERN})",
    re.I,
)
_ZIP_FIELDS = {'patient_zip', 'payer_zip', 'insured_zip'}
_ZIP = re.compile(
    r"\b(?P<cue>(?:(?:the\s+)?(?:patient|insured|insurer|insurance)(?:'s)?\s+|my\s+)?(?:zip(?: code)?|postal code))\s*(?:is|was|:)?\s*(?P<zip>\d{5}(?:-\d{4})?)",
    re.I,
)
_CONTAINERS = {
    'patient_address', 'insured_address', 'payer_address',
    'patient_city', 'insured_city', 'payer_city',
    'patient_state', 'insured_state', 'payer_state',
}
_TRAILING_ADMIN = re.compile(
    r'(?:,?\s*(?:(?:street(?: address)?|city|state|zip(?: code)?|postal code)\s*(?:is|was|:)?)\s*)$',
    re.I,
)
_SEX_FIELDS = {'sex', 'insured_sex'}
_NPI_FIELDS = {'referring_provider_npi', 'provider_npi', 'rendering_npi', 'facility_npi'}
_INSURANCE_TYPE = re.compile(
    r"\b(?:insurance type|type of insurance)\s*(?:is|was|:)\s*(?P<value>Medicare|Medicaid|TRICARE|CHAMPVA|Group Health Plan|FECA(?: Black Lung)?|Other)\b",
    re.I,
)
_INSURED_SEX = re.compile(
    r"\binsured(?:'s)?\s+(?:sex|gender)\s*(?:is|was|:)\s*(?P<value>male|female|m|f)\b",
    re.I,
)
_UNABLE_WORK = re.compile(
    rf"\b(?:unable to work|off work|out of work)(?:\s+from)?\s+(?P<from>{DATE_PATTERN})(?:\s+(?:to|through|until)\s+(?P<to>{DATE_PATTERN}))?",
    re.I,
)
_HOSPITAL = re.compile(
    rf"\b(?:hospitaliz(?:ed|ation)|admitted(?: to (?:the )?hospital)?)\s+(?:from\s+|on\s+)?(?P<from>{DATE_PATTERN})(?:\s+(?:to|through|until)\s+(?P<to>{DATE_PATTERN}))?",
    re.I,
)
_REFERRING_NAME = re.compile(
    r"\b(?:the\s+)?(?:referring|ordering|supervising)\s+(?:provider|physician|doctor)(?:\s+name)?\s*(?:is|was|:)\s*(?P<name>(?:Dr\.?\s*)?[A-Za-z][A-Za-z'-]*(?:\s+[A-Za-z][A-Za-z'-]*)+)(?=\s*(?:\.|$|,|NPI))",
    re.I,
)
_REFERRING_NPI = re.compile(
    r"\b(?:the\s+)?(?:referring|ordering|supervising)\s+(?:provider|physician|doctor)?\s*NPI\s*(?:is|was|:)\s*(?P<npi>\d{10})\b",
    re.I,
)
_INSURED_ID = re.compile(
    r"\b(?P<cue>(?:the\s+)?(?:insurer|insured|member)\s+id|id on my insurance card|insurance number)\s*(?:is|was|:|reads)?\s*(?P<value>[A-Za-z0-9][A-Za-z0-9-]{4,24})",
    re.I,
)
_HOSPITAL_CUE = re.compile(r'hospitaliz|admitted', re.I)
# The 1-epoch admin head over-tags these categories. Keep a span only when the
# current clause actually names that field.
_ADMIN_CUES = {
    'hospitalization_from': _HOSPITAL_CUE,
    'hospitalization_to': _HOSPITAL_CUE,
    'insured_name': re.compile(r"\binsured(?:'s)?\s+name\b|\bpolicyholder name\b|\bthe (?:insured|subscriber) is\b", re.I),
    'insured_address': re.compile(r"\binsured(?:'s)?\s+(?:street\s+)?address\b|\binsured residence\b|\bpolicyholder lives\b", re.I),
    'insured_city': re.compile(r"\binsured(?:'s)?\s+city\b", re.I),
    'insured_state': re.compile(r"\binsured(?:'s)?\s+state\b", re.I),
    'insured_zip': re.compile(r"\binsured(?:'s)?\s+(?:zip|postal code)\b", re.I),
    'insured_phone': re.compile(r"\binsured(?:'s)?\s+(?:phone|telephone|cell|mobile)\b", re.I),
    'insured_id': re.compile(r"\b(?:insurer id|insured id|member id|id on my insurance card|insurance number)\b", re.I),
    'payer_address': re.compile(r"\b(?:insurance(?: company)?|insurer|payer|carrier)\s+(?:street\s+)?address\b|\bmail the claim to\b", re.I),
    'payer_city': re.compile(r"\b(?:insurance(?: company)?|insurer|payer|carrier)\s+city\b", re.I),
    'payer_state': re.compile(r"\b(?:insurance(?: company)?|insurer|payer|carrier)\s+state\b", re.I),
    'payer_zip': re.compile(r"\b(?:insurance(?: company)?|insurer|payer|carrier)\s+(?:zip|postal code)\b", re.I),
    'referring_provider_npi': re.compile(r'\b(?:referring|ordering|supervising)\s+(?:provider|physician|doctor)?\s*NPI\b', re.I),
    'insurance_type': re.compile(r'\binsurance type\b|\btype of insurance\b', re.I),
}


def _clause(text, start, end):
    left = max([text.rfind(mark, 0, start) for mark in '.!?;'] + [-1]) + 1
    rights = [text.find(mark, end) for mark in '.!?;']
    right = min((i for i in rights if i != -1), default=len(text))
    return text[left:right]


def _hospital_slot(text, start, end):
    for match in _HOSPITAL.finditer(text):
        if start < match.end('from') and end > match.start('from'):
            return 'hospitalization_from'
        if match['to'] and start < match.end('to') and end > match.start('to'):
            return 'hospitalization_to'
    return None


def _drop_uncued_admin(turns, findings):
    """Drop admin-head tags whose clause never names that CMS-1500 field."""
    sources = {t.id: t for t in turns}
    kept = []
    for finding in findings:
        if finding.category not in _ADMIN_CUES or len(finding.evidence) != 1:
            kept.append(finding)
            continue
        ev = finding.evidence[0]
        turn = sources.get(ev.turn_id)
        if turn is None or type(ev.start) is not int or type(ev.end) is not int:
            kept.append(finding)
            continue
        category = finding.category
        if category in {'hospitalization_from', 'hospitalization_to'}:
            slot = _hospital_slot(turn.text, ev.start, ev.end)
            if slot:
                finding = replace(finding, category=slot)
                category = slot
        cue = _ADMIN_CUES[category]
        if cue.search(_clause(turn.text, ev.start, ev.end)):
            kept.append(finding)
    return kept


def repair_source_spans(turns: list[Turn], findings: list[Finding]) -> list[Finding]:
    sources = {t.id: t for t in turns}
    repaired = []
    seen_dates = set()
    for finding in findings:
        if len(finding.evidence) != 1:
            repaired.append(finding)
            continue
        ev = finding.evidence[0]
        turn = sources.get(ev.turn_id)
        if turn is None or type(ev.start) is not int or type(ev.end) is not int or not 0 <= ev.start < ev.end <= len(turn.text) or turn.text[ev.start:ev.end] != finding.value:
            repaired.append(finding)
            continue
        start, end = ev.start, ev.end
        if finding.category in _DATE_CATEGORIES | {'symptom', 'diagnosis', 'procedure', 'sex', 'insured_sex'}:
            while end > start and turn.text[end-1] in ' ,;:.!?':
                end -= 1
        if finding.category in {'symptom', 'diagnosis', 'procedure'}:
            trailing = re.search(r"\s+(?:and|or)$", turn.text[start:end], re.I)
            if trailing:
                end = start + trailing.start()
        if end <= start:
            repaired.append(finding)
            continue
        if accident_location_span(finding.category, turn.text, start):
            continue
        if finding.category in _DATE_CATEGORIES:
            candidates = [m for m in DATE_RE.finditer(turn.text) if m.start() <= start < end <= m.end()]
            if len(candidates) == 1:
                start, end = candidates[0].span()
                identity = (turn.id, start, end, finding.category)
                if identity in seen_dates:
                    continue
                seen_dates.add(identity)
        label = _LEADING_LABELS.get(finding.category)
        if label:
            match = re.match(label, turn.text[start:end])
            if match and match.end() < end - start:
                start += match.end()
        category = retarget_category(finding.category, turn.text, start)
        repaired.append(replace(finding, category=category, value=turn.text[start:end],
                                evidence=[Evidence(turn.id, ev.quote, start, end)]))
    repaired[:] = _drop_uncued_admin(turns, repaired)
    # Explicit labels recover a complete value the model missed or split.
    used_ids = {f.id for f in repaired}

    def overlapping(turn, start, end):
        return [f for f in repaired if any(
            e.turn_id == turn.id and type(e.start) is int and type(e.end) is int and e.start < end and start < e.end
            for e in f.evidence)]

    def add_labeled(turn, start, end, category, value, replaceable=None):
        hits = overlapping(turn, start, end)
        same = [f for f in hits if replaceable and f.category in replaceable]
        others = [f for f in hits if f not in same]
        containers = [f for f in others if f.category in _CONTAINERS]
        if others and len(containers) != len(others) and not same:
            return
        kept = []
        for finding in repaired:
            if finding in same:
                continue
            if finding in containers:
                ev = finding.evidence[0]
                if type(ev.start) is not int or type(ev.end) is not int or not ev.start <= start < end <= ev.end:
                    kept.append(finding)
                    continue
                prefix = turn.text[ev.start:start]
                while True:
                    stripped = _TRAILING_ADMIN.sub('', prefix).rstrip(' ,;:')
                    if stripped == prefix:
                        break
                    prefix = stripped
                new_end = ev.start + len(prefix)
                if new_end > ev.start:
                    kept.append(replace(finding, value=turn.text[ev.start:new_end],
                                        evidence=[Evidence(turn.id, ev.quote, ev.start, new_end)]))
                continue
            kept.append(finding)
        repaired[:] = kept
        if same:
            repaired.append(replace(same[0], category=category, value=value,
                                    evidence=[Evidence(turn.id, turn.text, start, end)]))
            return
        id_ = f'explicit_{turn.id}_{start}'
        while id_ in used_ids:
            id_ += '_'
        used_ids.add(id_)
        repaired.append(Finding(id_, category, value, [Evidence(turn.id, turn.text, start, end)]))

    def owner_category(cue, patient_key, insured_key, payer_key):
        if re.search(r'\b(?:insurer|insurance|payer)\b', cue, re.I):
            return payer_key
        if re.search(r'\binsured\b', cue, re.I):
            return insured_key
        return patient_key

    for turn in turns:
        for match in _BIRTH.finditer(turn.text):
            start, end = match.span('date')
            category = 'insured_birth_date' if re.search(r'\binsured', match['cue'], re.I) else 'birth_date'
            add_labeled(turn, start, end, category, match['date'], _DATE_CATEGORIES)
        for match in _ZIP.finditer(turn.text):
            start, end = match.span('zip')
            add_labeled(turn, start, end, owner_category(match['cue'], 'patient_zip', 'insured_zip', 'payer_zip'),
                        match['zip'], _ZIP_FIELDS)
        for match in _PHONE_SPAN.finditer(turn.text):
            start, end = match.span()
            hits = [f for f in overlapping(turn, start, end) if f.category in _PHONE_FIELDS]
            if not hits:
                continue
            cue = re.split(r'[.!?;]', turn.text[:start])[-1]
            owner = owner_category(cue, 'patient_phone', 'insured_phone', None)
            if not owner:
                repaired[:] = [f for f in repaired if f not in hits]
                continue
            add_labeled(turn, start, end, owner, match.group(), _PHONE_FIELDS)
        for match in _PHONE.finditer(turn.text):
            start, end = match.span('phone')
            owner = owner_category(match['cue'], 'patient_phone', 'insured_phone', None)
            if not owner:
                continue
            add_labeled(turn, start, end, owner, match['phone'], _PHONE_FIELDS)
        for match in _INSURANCE_TYPE.finditer(turn.text):
            start, end = match.span('value')
            add_labeled(turn, start, end, 'insurance_type', match['value'], {'insurance_type'})
        for match in _INSURED_SEX.finditer(turn.text):
            start, end = match.span('value')
            add_labeled(turn, start, end, 'insured_sex', match['value'], _SEX_FIELDS)
        for match in _UNABLE_WORK.finditer(turn.text):
            start, end = match.span('from')
            add_labeled(turn, start, end, 'unable_work_from', match['from'], _DATE_CATEGORIES)
            if match['to']:
                start, end = match.span('to')
                add_labeled(turn, start, end, 'unable_work_to', match['to'], _DATE_CATEGORIES)
        for match in _HOSPITAL.finditer(turn.text):
            start, end = match.span('from')
            add_labeled(turn, start, end, 'hospitalization_from', match['from'], _DATE_CATEGORIES)
            if match['to']:
                start, end = match.span('to')
                add_labeled(turn, start, end, 'hospitalization_to', match['to'], _DATE_CATEGORIES)
        for match in _REFERRING_NAME.finditer(turn.text):
            start, end = match.span('name')
            add_labeled(turn, start, end, 'referring_provider_name', match['name'],
                        {'patient_name', 'insured_name', 'referring_provider_name'})
        for match in _REFERRING_NPI.finditer(turn.text):
            start, end = match.span('npi')
            add_labeled(turn, start, end, 'referring_provider_npi', match['npi'], _NPI_FIELDS)
        for match in _INSURED_ID.finditer(turn.text):
            start, end = match.span('value')
            add_labeled(turn, start, end, 'insured_id', match['value'], {'insured_id'})
    return _drop_uncued_admin(turns, repaired)
