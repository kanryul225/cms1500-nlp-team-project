"""Source-bound repairs for structured spans, alongside learned BERT extraction.

This layer never supplies an unstated value, merges dates across turns, or
changes clinical meaning. Boundary cleanup removes stray trailing punctuation
and conjunctions. Every repaired value keeps exact source offsets.
"""
from dataclasses import replace
import re

from .dates import DATE_PATTERN, DATE_RE
from .form_fields import FIELD_DEFINITIONS
from .schema import Evidence, Finding, Turn

_DATE_CATEGORIES = {d.category for d in FIELD_DEFINITIONS if d.kind == 'date'}
_LEADING_LABELS = {
    'patient_address': r'(?i)^(?:for correspondence,?\s*)?(?:use\s+)?(?:street(?: address)?\s*:?\s+)',
    'patient_city': r'(?i)^city\s*:?\s+',
    'patient_state': r'(?i)^state\s*:?\s+',
    'patient_zip': r'(?i)^(?:zip(?: code)?|postal code)\s*:?\s+',
}
_BIRTH = re.compile(rf"\b(?P<cue>(?:(?:the\s+)?(?:patient|insured)(?:'s)?\s+|my\s+)?(?:birth\s*(?:date|day)|date of birth|DOB)|(?:I\s+was\s+)?born)\s*(?:is\s+|of\s+|on\s+|:\s*)?(?P<date>{DATE_PATTERN})(?![\w/\d-])", re.I)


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
        repaired.append(replace(finding, value=turn.text[start:end],
                                evidence=[Evidence(turn.id, ev.quote, start, end)]))
    # Explicit birth-date labels also cover a complete date missed by the model.
    # Other date types require model evidence or an explicit field label.
    used_ids = {f.id for f in repaired}
    for turn in turns:
        for match in _BIRTH.finditer(turn.text):
            start, end = match.span('date')
            category = 'insured_birth_date' if re.search(r'\binsured', match['cue'], re.I) else 'birth_date'
            overlapping = [f for f in repaired if any(e.turn_id == turn.id and type(e.start) is int and type(e.end) is int and e.start < end and start < e.end for e in f.evidence)]
            date_overlaps = [f for f in overlapping if f.category in _DATE_CATEGORIES]
            if date_overlaps:
                chosen = date_overlaps[0]
                repaired = [f for f in repaired if f not in date_overlaps]
                repaired.append(replace(chosen, category=category, value=match['date'],
                                        evidence=[Evidence(turn.id, turn.text, start, end)]))
                continue
            if overlapping:
                continue
            id_ = f'explicit_{turn.id}_{start}'
            while id_ in used_ids:
                id_ += '_'
            used_ids.add(id_)
            repaired.append(Finding(id_, category, match['date'], [Evidence(turn.id, turn.text, start, end)]))
    return repaired
