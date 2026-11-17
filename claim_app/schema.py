"""Shared contracts. Agree on changes here before changing module interfaces."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Category = Literal["patient_name", "birth_date", "sex", "service_date", "symptom", "diagnosis", "procedure"]
Assertion = Literal["affirmed", "negated", "uncertain"]
Timing = Literal["current", "historical", "planned", "unknown"]
Subject = Literal["patient", "family", "other", "unknown"]


@dataclass
class Turn:
    id: str
    speaker: str
    text: str


@dataclass
class Evidence:
    turn_id: str
    quote: str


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
    status: Literal["missing", "suggested", "user_entered"] = "missing"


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
