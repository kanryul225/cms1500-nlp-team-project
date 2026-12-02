"""Shared contracts. Agree on changes here before changing module interfaces."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

# Runtime validation uses SUPPORTED_CATEGORIES in form_fields.py, the shared
# source of truth for full-form categories plus intermediate clinical facts.
Category = str
Assertion = Literal["affirmed", "negated", "uncertain"]
Timing = Literal["current", "historical", "planned", "unknown"]
Subject = Literal["patient", "family", "insured", "other_insured", "provider", "facility", "insurer", "other", "unknown"]


@dataclass
class Turn:
    id: str
    speaker: str
    text: str


@dataclass
class Evidence:
    turn_id: str
    quote: str
    # Optional entity offsets into the original source turn, end exclusive.
    # The quote may retain the full turn for review while context is localized.
    start: int | None = None
    end: int | None = None


@dataclass
class Finding:
    id: str
    category: Category
    value: str
    evidence: list[Evidence]
    # None means context has not yet been assessed; never default to confirmed.
    assertion: Assertion | None = None
    timing: Timing | None = None
    subject: Subject | None = None
    # Explicit associations prevent unrelated diagnoses/services being merged.
    service_line: int | None = None
    diagnosis_slot: str | None = None


@dataclass
class CodeCandidate:
    finding_id: str
    system: Literal["ICD-10-CM", "CPT", "HCPCS"]
    code: str
    description: str
    version: str
    reference: str
    # Candidates are review suggestions, never automatically accepted codes.


@dataclass
class Field:
    key: str
    box: str
    label: str
    value: str = ""
    source_ids: list[str] = field(default_factory=list)
    status: Literal["missing", "suggested", "user_entered", "review_required"] = "missing"
    section: str = ""
    manual_only: bool = False
    service_line: int | None = None
    diagnosis_slot: str | None = None


@dataclass
class Issue:
    target: str
    kind: str
    message: str


@dataclass
class PipelineResult:
    turns: list[Turn]
    findings: list[Finding]
    codes: list[CodeCandidate]
    fields: list[Field]
    issues: list[Issue]
    mode: str
