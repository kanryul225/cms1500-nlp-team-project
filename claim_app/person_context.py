"""Explicit person bindings for administrative facts, without adding facts.

NER emits legacy person-name candidates. These bindings keep a named relative
or insured person from becoming the patient merely because the patient speaks.
Unknown pronouns abstain rather than borrowing the speaker's identity.
"""
import re
from collections import defaultdict

_FAMILY = re.compile(r'\b(?:husband|wife|spouse|mother|father|mom|dad|sister|brother|son|daughter|parent|grandmother|grandfather)\b',re.I)
_SELF = re.compile(r"\b(?:my (?:full )?name(?: is)?|I am|I'm|register me as|patient(?:'s)? name(?: is)?|the patient is)\s*$",re.I)
_INSURED_BEFORE = re.compile(r'\binsured(?: person| name)?(?: is)?\s*$',re.I)
_INSURED_AFTER = re.compile(r'\s+is (?:the )?insured\b',re.I)
_PAYER_CUE = re.compile(r'(?i)\b(?:insurer|insurance(?:\s+company)?|payer)\b')
_INSURED_CUE = re.compile(r"(?i)\binsured(?:'s)?\b")
_REFERRING_CUE = re.compile(r'(?i)\b(?:referring|ordering|supervising)\s+(?:provider|physician|doctor)\b')
_ACCIDENT_CUE = re.compile(r'(?i)\b(?:auto|car|motor vehicle)\s+accident\b')
_OWNER_CATEGORIES = {
    'payer': {
        'patient_address': 'payer_address', 'patient_city': 'payer_city',
        'patient_state': 'payer_state', 'patient_zip': 'payer_zip',
        'insured_address': 'payer_address', 'insured_city': 'payer_city',
        'insured_state': 'payer_state', 'insured_zip': 'payer_zip',
    },
    'insured': {
        'patient_name': 'insured_name', 'patient_address': 'insured_address',
        'patient_city': 'insured_city', 'patient_state': 'insured_state',
        'patient_zip': 'insured_zip', 'patient_phone': 'insured_phone',
        'birth_date': 'insured_birth_date', 'sex': 'insured_sex',
        'payer_address': 'insured_address', 'payer_city': 'insured_city',
        'payer_state': 'insured_state', 'payer_zip': 'insured_zip',
    },
    'referring': {
        'patient_name': 'referring_provider_name',
        'rendering_npi': 'referring_provider_npi',
        'provider_npi': 'referring_provider_npi',
    },
}


def mention_name_role(text, start, end):
    before = re.split(r'[.!?;]', text[:start])[-1]
    after = text[end:]
    if _SELF.search(before):
        return 'patient'
    if _FAMILY.search(before):
        return 'family'
    if _INSURED_BEFORE.search(before) or _INSURED_AFTER.match(after):
        return 'insured'
    return None


def clause_owner(text, start):
    """Role from the current clause only; a later insured/payer sentence must not relabel this span."""
    prefix = re.split(r'[.!?;]', text[:start])[-1]
    if _PAYER_CUE.search(prefix):
        return 'payer'
    if _INSURED_CUE.search(prefix):
        return 'insured'
    if _REFERRING_CUE.search(prefix):
        return 'referring'
    return None


def accident_location_span(category, text, start):
    """Accident place belongs in Box 10b, not the patient's city/state."""
    if category not in {'patient_city', 'patient_state'}:
        return False
    prefix = re.split(r'[.!?;]', text[:start])[-1]
    return bool(_ACCIDENT_CUE.search(prefix))


def retarget_category(category, text, start):
    owner = clause_owner(text, start)
    if owner:
        return _OWNER_CATEGORIES.get(owner, {}).get(category, category)
    return category


def explicit_bindings(turns,findings):
    sources={t.id:t for t in turns}
    bindings=defaultdict(set)
    for f in findings:
        if f.category not in {'patient_name','insured_name','other_insured_name'}:continue
        for ev in f.evidence:
            source=sources.get(ev.turn_id)
            if source is None or type(ev.start) is not int or type(ev.end) is not int:continue
            role=mention_name_role(source.text, ev.start, ev.end)
            if role:bindings[' '.join(f.value.casefold().split())].add(role)
    return bindings


def administrative_subject(item,turns,bindings,default):
    if item.category in {'patient_name','insured_name','other_insured_name'}:
        sources={t.id:t for t in turns}
        for ev in item.evidence:
            source=sources.get(ev.turn_id)
            if source is None or type(ev.start) is not int or type(ev.end) is not int:continue
            local=mention_name_role(source.text, ev.start, ev.end)
            if local:
                return local
        roles=bindings.get(' '.join(item.value.casefold().split()),set())
        if 'patient' in roles and len(roles)>1:return 'unknown'
        if 'patient' in roles:return 'patient'
        if 'insured' in roles:return 'insured'
        if 'family' in roles:return 'family'
    if item.category not in {'birth_date','insured_birth_date'}:return default
    source_indices={t.id:i for i,t in enumerate(turns)}
    for ev in item.evidence:
        i=source_indices.get(ev.turn_id)
        if i is None or type(ev.start) is not int:continue
        prefix=re.split(r'[.!?;]',turns[i].text[:ev.start])[-1].strip()
        if not re.match(r'(?:His|Her|Their)\b',prefix,re.I):continue
        earlier=turns[i].text[:ev.start-len(prefix)]
        if not earlier.strip() and i>0:earlier=turns[i-1].text
        if _FAMILY.search(earlier):return 'family'
        for name,roles in bindings.items():
            if name and name in earlier.casefold():
                if 'patient' in roles and len(roles)==1:return 'patient'
                if 'insured' in roles:return 'insured'
                if roles=={'family'}:return 'family'
        return 'unknown'
    return default


def explicitly_rejected(item,sources):
    """Recognize an explicit correction, not an uncertain alternative diagnosis."""
    if item.category not in {'birth_date','insured_birth_date','patient_name'}:return False
    for ev in item.evidence:
        source=sources.get(ev.turn_id)
        if source is None or type(ev.start) is not int or type(ev.end) is not int:continue
        prefix=re.split(r'[.!?;]',source.text[:ev.start])[-1]
        tail=source.text[ev.end:]
        if re.search(r'\b(?:correct|corrected)\b',prefix,re.I):continue
        if re.search(r'\b(?:accidentally|incorrectly|mistakenly)\s+wrote\b',prefix,re.I):return True
        if re.match(r'[^.!?]*[.!?]\s*(?:That|This)(?: entry| date| information)?\s+(?:is|was)\s+(?:wrong|incorrect|a mistake)\b',tail,re.I):return True
    return False
