"""Explicit complete dates only; never infer a missing day, year, or century."""
from datetime import datetime
import re

MONTH = r'(?:January|February|March|April|May|June|July|August|September|October|November|December|Jan\.?|Feb\.?|Mar\.?|Apr\.?|Jun\.?|Jul\.?|Aug\.?|Sep\.?|Sept\.?|Oct\.?|Nov\.?|Dec\.?)'
DATE_PATTERN = rf'(?:\d{{4}}-\d{{1,2}}-\d{{1,2}}|\d{{1,2}}/\d{{1,2}}/\d{{4}}|{MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,\s*|\s+)\d{{4}}|\d{{1,2}}(?:st|nd|rd|th)?\s+{MONTH}\s+\d{{4}})'
DATE_RE = re.compile(rf'(?<![\w/\d-]){DATE_PATTERN}(?![\w/\d-])', re.I)


def normalize_date(value: str) -> str:
    value = ' '.join(value.split())
    if not DATE_RE.fullmatch(value):
        raise ValueError('Use a complete date such as 1990-08-24, 08/24/1990, or August 24, 1990; missing components and relative dates need review.')
    clean = re.sub(r'(?<=\d)(?:st|nd|rd|th)\b', '', value, flags=re.I)
    clean = re.sub(r'\bSept\.?\b', 'Sep', clean, flags=re.I)
    clean = clean.replace(',', ' ').replace('.', '')
    clean = ' '.join(clean.split())
    for fmt in ('%Y-%m-%d', '%m/%d/%Y', '%B %d %Y', '%b %d %Y', '%d %B %Y', '%d %b %Y'):
        try:
            parsed = datetime.strptime(clean, fmt).date()
            if parsed.year < 1800:
                break
            return parsed.isoformat()
        except ValueError:
            pass
    raise ValueError('The date is invalid or outside the supported year range 1800–9999. Check month, day, and four-digit year.')
