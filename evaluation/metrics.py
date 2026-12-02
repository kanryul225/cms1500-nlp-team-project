"""Phase 1 NLP metrics. Field-level scoring remains a Phase 2 placeholder.

Matching rules
--------------
Extraction (IDs ignored): a predicted finding matches a gold finding when
category, whitespace/case-normalized value, source turn IDs, and optional
service_line / diagnosis_slot agree. Matching is a multiset, so extra copies
of the same mention are false positives. Synonyms are not equivalent.

Evidence: the same rule plus normalized quote text. A matching quote is not
semantic entailment; ``value_in_quote_rate`` only checks that the normalized
value appears in some cited quote.

Context, isolated (Member B): findings are aligned by gold ID. Extra predicted
IDs are ignored so extraction span errors do not change the score. Unmatched
gold IDs count as errors. Denominator for each attribute is ``len(expected)``.

Context, integrated: mentions are aligned with the extraction key (not IDs).
Only matched pairs contribute attribute hits; unmatched gold mentions are
errors. Use this after running extraction and context together.

Empty predicted or expected lists yield 0, never 1.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from typing import get_args

from claim_app.schema import Finding, Issue, Subject

_CONTEXT_ATTRS = ("assertion", "timing", "subject")
_LABELS = {
    "assertion": ("affirmed", "negated", "uncertain"),
    "timing": ("current", "historical", "planned", "unknown"),
    "subject": get_args(Subject),
}

def evaluate_fields(predicted: dict[str, str], expected: dict[str, str]) -> dict[str, float]:
    """Use all expected keys; normalize values with documented rules.

    Report populated-field precision/recall/F1, missing-field correctness, and
    unsupported-fill rate separately. State the denominator for each metric.
    Empty/empty matches must not inflate populated-field accuracy. Missing keys
    and extra predictions need explicit treatment. Use held-out annotations.
    """
    raise NotImplementedError("TODO F: implement evaluate_fields in evaluation/metrics.py")


def _normalize(value: str) -> str:
    return " ".join(value.casefold().split())


def _prf(true_positives: int, predicted_n: int, expected_n: int) -> tuple[float, float, float]:
    precision = true_positives / predicted_n if predicted_n else 0.0
    recall = true_positives / expected_n if expected_n else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    return precision, recall, f1


def _extraction_key(item: Finding, *, with_quotes: bool) -> tuple:
    evidence = (
        tuple(sorted({(ev.turn_id, _normalize(ev.quote)) for ev in item.evidence}))
        if with_quotes
        else tuple(sorted({ev.turn_id for ev in item.evidence}))
    )
    return (
        item.category,
        _normalize(item.value),
        evidence,
        getattr(item, "service_line", None),
        getattr(item, "diagnosis_slot", None),
    )


def _value_in_quotes(item: Finding) -> bool:
    value = _normalize(item.value)
    if not value:
        return False
    return any(value in _normalize(ev.quote) for ev in item.evidence)


def evaluate_extraction(predicted: list[Finding], expected: list[Finding]) -> dict[str, float]:
    """Mention precision/recall/F1 plus source-evidence scores.

    IDs and context labels are ignored. Case and whitespace are normalized.
    """
    pred_keys = Counter(_extraction_key(item, with_quotes=False) for item in predicted)
    gold_keys = Counter(_extraction_key(item, with_quotes=False) for item in expected)
    true_positives = sum((pred_keys & gold_keys).values())
    precision, recall, f1 = _prf(true_positives, len(predicted), len(expected))

    pred_quotes = Counter(_extraction_key(item, with_quotes=True) for item in predicted)
    gold_quotes = Counter(_extraction_key(item, with_quotes=True) for item in expected)
    evidence_tp = sum((pred_quotes & gold_quotes).values())
    evidence_precision, evidence_recall, evidence_f1 = _prf(
        evidence_tp, len(predicted), len(expected)
    )
    supported = sum(1 for item in predicted if _value_in_quotes(item))
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "evidence_precision": evidence_precision,
        "evidence_recall": evidence_recall,
        "evidence_f1": evidence_f1,
        "value_in_quote_rate": supported / len(predicted) if predicted else 0.0,
        "true_positives": float(true_positives),
        "false_positives": float(len(predicted) - true_positives),
        "false_negatives": float(len(expected) - true_positives),
        "predicted_n": float(len(predicted)),
        "expected_n": float(len(expected)),
    }


def evaluate_context(predicted: list[Finding], expected: list[Finding]) -> dict[str, float]:
    """Accuracy by gold finding ID; unmatched gold IDs count as errors.

    Denominator for each attribute is the number of expected findings. Extra
    predicted IDs are ignored so extraction span errors do not change the score.
    Per-label accuracy uses gold counts for that label as the denominator.
    """
    predicted_by_id = {item.id: item for item in predicted}
    n = len(expected)
    scores: dict[str, float] = {
        "n": float(n),
        "matched_n": 0.0,
        "assertion_accuracy": 0.0,
        "timing_accuracy": 0.0,
        "subject_accuracy": 0.0,
        "exact_context_accuracy": 0.0,
    }
    for attr, labels in _LABELS.items():
        for label in labels:
            scores[f"{attr}_{label}_n"] = 0.0
            scores[f"{attr}_{label}_accuracy"] = 0.0
            scores[f"{attr}_{label}_errors"] = 0.0
        scores[f"{attr}_errors"] = 0.0
    if n == 0:
        return scores

    exact = 0
    correct = {attr: 0 for attr in _CONTEXT_ATTRS}
    label_n: dict[str, Counter[str]] = {attr: Counter() for attr in _CONTEXT_ATTRS}
    label_correct: dict[str, Counter[str]] = {attr: Counter() for attr in _CONTEXT_ATTRS}
    matched_n = 0

    for gold in expected:
        pred = predicted_by_id.get(gold.id)
        if pred is not None:
            matched_n += 1
        attr_ok = True
        for attr in _CONTEXT_ATTRS:
            gold_label = getattr(gold, attr)
            pred_label = getattr(pred, attr) if pred is not None else None
            if gold_label in _LABELS[attr]:
                label_n[attr][gold_label] += 1
                if pred_label == gold_label:
                    label_correct[attr][gold_label] += 1
            if pred_label == gold_label and gold_label is not None:
                correct[attr] += 1
            else:
                attr_ok = False
        if attr_ok:
            exact += 1

    scores["matched_n"] = float(matched_n)
    for attr in _CONTEXT_ATTRS:
        scores[f"{attr}_accuracy"] = correct[attr] / n
        scores[f"{attr}_errors"] = float(n - correct[attr])
        for label in _LABELS[attr]:
            denom = label_n[attr][label]
            scores[f"{attr}_{label}_n"] = float(denom)
            scores[f"{attr}_{label}_accuracy"] = (
                label_correct[attr][label] / denom if denom else 0.0
            )
            scores[f"{attr}_{label}_errors"] = float(denom - label_correct[attr][label])
    scores["exact_context_accuracy"] = exact / n
    return scores


def evaluate_integrated_context(
    predicted: list[Finding], expected: list[Finding]
) -> dict[str, float]:
    """Context accuracy after mention matching, for the joint pipeline.

    Aligns predicted and gold findings with the extraction key (not IDs).
    Unmatched gold mentions count as context errors.
    """
    remaining = list(predicted)
    aligned_pred: list[Finding] = []
    for gold in expected:
        gold_key = _extraction_key(gold, with_quotes=False)
        match_index = next(
            (i for i, item in enumerate(remaining) if _extraction_key(item, with_quotes=False) == gold_key),
            None,
        )
        if match_index is None:
            aligned_pred.append(replace(gold, assertion=None, timing=None, subject=None))
        else:
            aligned_pred.append(replace(remaining.pop(match_index), id=gold.id))
    scores = evaluate_context(aligned_pred, expected)
    extraction = evaluate_extraction(predicted, expected)
    scores["extraction_precision"] = extraction["precision"]
    scores["extraction_recall"] = extraction["recall"]
    scores["extraction_f1"] = extraction["f1"]
    scores["unmatched_predictions"] = float(len(remaining))
    return scores


def evaluate_unsupported_detection(
    predicted_issues: list[Issue],
    expected_unsupported_ids: set[str],
    candidate_ids: set[str] | None = None,
) -> dict[str, float]:
    """Precision/recall for blocking unsupported candidates.

    Predicted positives are finding IDs with kind ``unsupported``.
    ``supported_rejection_rate`` uses gold supported candidates as the
    denominator when ``candidate_ids`` is provided.
    """
    predicted_ids = {issue.target for issue in predicted_issues if issue.kind == "unsupported"}
    true_positive = len(predicted_ids & expected_unsupported_ids)
    false_positive = len(predicted_ids - expected_unsupported_ids)
    false_negative = len(expected_unsupported_ids - predicted_ids)
    precision, recall, f1 = _prf(
        true_positive, true_positive + false_positive, true_positive + false_negative
    )
    supported = set() if candidate_ids is None else candidate_ids - expected_unsupported_ids
    supported_n = len(supported)
    supported_rejection_rate = (
        len(predicted_ids & supported) / supported_n if supported_n else 0.0
    )
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "supported_rejection_rate": supported_rejection_rate,
        "supported_n": float(supported_n),
        "unsupported_true_positives": float(true_positive),
        "unsupported_false_positives": float(false_positive),
        "unsupported_false_negatives": float(false_negative),
    }

