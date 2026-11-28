"""Member A metrics. Does not assess Member B's contextual labels."""
from collections import Counter

from claim_app.schema import Finding


def _normalize(value: str) -> str:
    return " ".join(value.casefold().split())


def _key(item: Finding, *, with_quotes: bool) -> tuple:
    evidence = tuple(sorted({
        (ev.turn_id, _normalize(ev.quote)) if with_quotes else ev.turn_id
        for ev in item.evidence
    }))
    return item.category, _normalize(item.value), evidence, item.service_line, item.diagnosis_slot


def evaluate_extraction(predicted: list[Finding], expected: list[Finding]) -> dict[str, float]:
    """Multiset matching of category, normalized value, source turns and indices.

    IDs and B-owned labels are ignored. Case and whitespace are normalized;
    synonyms and abbreviations are not treated as equivalent. Repeated false
    predictions count as false positives. Quote metrics additionally require
    exact normalized evidence text. Empty denominators produce 0, not 1.
    Neither metric is a clinical semantic-entailment judgment.
    """
    pred = Counter(_key(f, with_quotes=False) for f in predicted)
    gold = Counter(_key(f, with_quotes=False) for f in expected)
    tp = sum((pred & gold).values())
    precision = tp / len(predicted) if predicted else 0.0
    recall = tp / len(expected) if expected else 0.0
    pred_quotes = Counter(_key(f, with_quotes=True) for f in predicted)
    gold_quotes = Counter(_key(f, with_quotes=True) for f in expected)
    evidence_tp = sum((pred_quotes & gold_quotes).values())
    return {
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "evidence_precision": evidence_tp / len(predicted) if predicted else 0.0,
        "evidence_recall": evidence_tp / len(expected) if expected else 0.0,
        "true_positives": float(tp), "false_positives": float(len(predicted) - tp),
        "false_negatives": float(len(expected) - tp),
    }
