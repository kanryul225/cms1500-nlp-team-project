"""Reproducible Part B evaluation without the web interface."""
from __future__ import annotations

import json
import os
from dataclasses import replace

from claim_app.context import resolve_context
from claim_app.context_data import examples_for_split
from claim_app.schema import Evidence, Finding, Turn
from claim_app.validation import validate_extraction
from evaluation.metrics import (
    evaluate_context,
    evaluate_extraction,
    evaluate_integrated_context,
    evaluate_unsupported_detection,
)


def _gold_from_split(split: str) -> tuple[list[Turn], list[Finding]]:
    turns: list[Turn] = []
    findings: list[Finding] = []
    for ex in examples_for_split(split):
        turn_id = f"t-{ex['id']}"
        turns.append(Turn(turn_id, ex["speaker"], ex["turn"]))
        findings.append(
            Finding(
                id=ex["id"],
                category=ex["category"],  # type: ignore[arg-type]
                value=ex["value"],
                evidence=[Evidence(turn_id, ex["quote"])],
                assertion=ex["assertion"],  # type: ignore[arg-type]
                timing=ex["timing"],  # type: ignore[arg-type]
                subject=ex["subject"],  # type: ignore[arg-type]
            )
        )
    return turns, findings


def _run_context(split: str) -> dict[str, float]:
    turns, expected = _gold_from_split(split)
    unlabeled = [
        replace(item, assertion=None, timing=None, subject=None) for item in expected
    ]
    predicted = resolve_context(turns, unlabeled)
    return evaluate_context(predicted, expected)


def _run_extraction(split: str) -> dict[str, float] | None:
    """Score extract_information when Part A is implemented; otherwise skip."""
    turns, expected = _gold_from_split(split)
    unlabeled = [
        replace(item, assertion=None, timing=None, subject=None) for item in expected
    ]
    try:
        from claim_app.extraction import extract_information

        predicted = extract_information(turns)
    except NotImplementedError:
        return None
    extraction = evaluate_extraction(predicted, unlabeled)
    integrated = evaluate_integrated_context(
        resolve_context(turns, predicted), expected
    )
    return {**extraction, **{f"integrated_{k}": v for k, v in integrated.items()}}


def _run_unsupported(split: str) -> dict[str, float]:
    turns, supported = _gold_from_split(split)
    predicted_issues: list = []
    expected_unsupported: set[str] = set()
    mixed: list[Finding] = []
    for item in supported:
        mixed.append(item)
        fake = replace(
            item,
            id=f"{item.id}-fake",
            value="invented-unrelated-condition",
        )
        mixed.append(fake)
        expected_unsupported.add(fake.id)
    predicted_issues = validate_extraction(turns, mixed)
    return evaluate_unsupported_detection(
        predicted_issues,
        expected_unsupported,
        {item.id for item in mixed},
    )


def main() -> None:
    backend = os.environ.get("CLAIM_CONTEXT_BACKEND", "auto")
    payload = {
        "backend": backend,
        "heldout_context": _run_context("heldout"),
        "dev_context": _run_context("dev"),
        "heldout_extraction": _run_extraction("heldout"),
        "heldout_unsupported": _run_unsupported("heldout"),
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
