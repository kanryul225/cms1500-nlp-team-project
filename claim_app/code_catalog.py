"""Local lexical retrieval over shipped code catalogs.

Candidates are review suggestions requiring human confirmation; this module
never fills form fields and performs no remote lookup. CPT is not shipped.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import csv
import re

CATALOG_DIR = Path(__file__).resolve().parent.parent / "data/code_catalogs"
_FILES = {"ICD-10-CM": "icd10cm_demo.csv", "HCPCS": "hcpcs_demo.csv"}
# Optional complete CMS release dropped in by the user; see the catalog README.
_FULL_ICD10 = "icd10cm_codes.txt"
_STOP = {"a", "an", "and", "by", "due", "for", "in", "of", "on", "or", "other", "the", "to"}
# Lay phrases mapped onto catalog wording before token matching, longest first.
_SYNONYMS = [
    ("flu shot", "influenza vaccine administration"),
    ("high blood pressure", "hypertension"),
    ("short of breath", "shortness of breath"),
    ("heart attack", "myocardial infarction"),
    ("stomach ache", "abdominal pain"),
    ("stomach pain", "abdominal pain"),
    ("belly pain", "abdominal pain"),
    ("throwing up", "vomiting"),
    ("sore throat", "pharyngitis"),
    ("ear infection", "otitis media"),
    ("pink eye", "conjunctivitis"),
    ("acid reflux", "reflux disease"),
    ("flu", "influenza"),
    ("uti", "urinary tract infection"),
    ("copd", "chronic obstructive pulmonary disease"),
    ("afib", "atrial fibrillation"),
]


@dataclass(frozen=True)
class CatalogEntry:
    system: str
    code: str
    description: str
    version: str
    reference: str


def _tokens(text: str) -> tuple[str, ...]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return tuple(word for word in words if word not in _STOP)


def _expand(text: str) -> str:
    text = text.lower()
    for phrase, replacement in _SYNONYMS:
        text = re.sub(rf"\b{re.escape(phrase)}\b", replacement, text)
    return text


@lru_cache(maxsize=None)
def load_catalog(system: str) -> tuple[CatalogEntry, ...]:
    if system not in _FILES:
        raise ValueError(f"Unknown code system: {system}")
    entries = []
    full = CATALOG_DIR / _FULL_ICD10
    if system == "ICD-10-CM" and full.is_file():
        for line in full.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split(None, 1)
            if len(parts) != 2:
                continue
            code = parts[0] if "." in parts[0] or len(parts[0]) <= 3 else f"{parts[0][:3]}.{parts[0][3:]}"
            entries.append(CatalogEntry(system, code, parts[1].strip(), "local-cms-release", full.name))
        return tuple(entries)
    path = CATALOG_DIR / _FILES[system]
    if not path.is_file():
        return ()
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            entries.append(CatalogEntry(system, row["code"].strip(), row["description"].strip(),
                                        "demo-subset", path.name))
    return tuple(entries)


def suggest_codes(text: str, system: str, limit: int = 3) -> list[CatalogEntry]:
    """Rank catalog entries by token overlap; return [] rather than guess."""
    query = _tokens(_expand(text))
    if not query:
        return []
    query_set = set(query)
    scored = []
    for entry in load_catalog(system):
        description_tokens = _tokens(entry.description)
        matched = query_set & set(description_tokens)
        coverage = len(matched) / len(query_set)
        # Multi-word queries must match at least two tokens: "emergency room"
        # must not surface ambulance codes on the word "emergency" alone.
        if not matched or coverage < 0.5 or (len(query_set) >= 2 and len(matched) < 2):
            continue
        specificity = len(matched) / len(description_tokens) if description_tokens else 0
        scored.append((-coverage, -specificity, len(entry.description), entry.code, entry))
    scored.sort(key=lambda item: item[:4])
    return [item[4] for item in scored[:limit]]
