"""Explicit person bindings for administrative facts, without adding facts.

NER emits legacy person-name candidates. These bindings keep a named relative
or insured person from becoming the patient merely because the patient speaks.
Unknown pronouns abstain rather than borrowing the speaker's identity.
"""
import re
from collections import defaultdict

_FAMILY = re.compile(r'\b(?:husband|wife|spouse|mother|father|mom|dad|sister|brother|son|daughter|parent|grandmother|grandfather)\b',re.I)
_SELF = re.compile(r"\b(?:my (?:full )?name(?: is)?|I am|I'm|register me as|patient(?:'s)? name(?: is)?|the patient is)\s*$",re.I)


def explicit_bindings(turns,findings):
    sources={t.id:t for t in turns}
    bindings=defaultdict(set)
    for f in findings:
        if f.category not in {'patient_name','insured_name','other_insured_name'}:continue
        for ev in f.evidence:
            source=sources.get(ev.turn_id)
            if source is None or type(ev.start) is not int or type(ev.end) is not int:continue
            before=re.split(r'[.!?;]',source.text[:ev.start])[-1]
            after=source.text[ev.end:]
            role=None
            if _SELF.search(before):role='patient'
            elif _FAMILY.search(before):role='family'
            elif re.search(r'\binsured(?: person| name)?(?: is)?\s*$',before,re.I) or re.match(r'\s+is (?:the )?insured\b',after,re.I):role='insured'
            if role:bindings[' '.join(f.value.casefold().split())].add(role)
    return bindings


def administrative_subject(item,turns,bindings,default):
    if item.category in {'patient_name','insured_name','other_insured_name'}:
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
