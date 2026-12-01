import unittest
from dataclasses import replace

from claim_app.schema import Evidence, Finding
from evaluation.metrics import (
    evaluate_context,
    evaluate_extraction,
    evaluate_fields,
    evaluate_integrated_context,
)


def _finding(fid, category, value, turn="t1", quote=None, **kwargs):
    text = quote if quote is not None else value
    return Finding(fid, category, value, [Evidence(turn, text)], **kwargs)


class ExtractionMetricsTests(unittest.TestCase):
    def test_exact_mentions_score_one(self):
        gold = [_finding("g1", "symptom", "cough")]
        pred = [_finding("p9", "symptom", "Cough")]
        scores = evaluate_extraction(pred, gold)
        self.assertEqual(scores["precision"], 1.0)
        self.assertEqual(scores["recall"], 1.0)
        self.assertEqual(scores["f1"], 1.0)
        self.assertEqual(scores["evidence_f1"], 1.0)

    def test_wrong_category_or_turn_is_a_miss(self):
        gold = [_finding("g1", "symptom", "cough", turn="t1")]
        pred = [_finding("p1", "diagnosis", "cough", turn="t1")]
        scores = evaluate_extraction(pred, gold)
        self.assertEqual(scores["true_positives"], 0.0)
        self.assertEqual(scores["false_positives"], 1.0)
        self.assertEqual(scores["false_negatives"], 1.0)

    def test_duplicate_predictions_are_false_positives(self):
        gold = [_finding("g1", "symptom", "cough")]
        pred = [_finding("p1", "symptom", "cough"), _finding("p2", "symptom", "cough")]
        scores = evaluate_extraction(pred, gold)
        self.assertEqual(scores["true_positives"], 1.0)
        self.assertEqual(scores["false_positives"], 1.0)
        self.assertEqual(scores["precision"], 0.5)
        self.assertEqual(scores["recall"], 1.0)

    def test_quote_mismatch_hurts_evidence_not_mention_f1(self):
        gold = [_finding("g1", "symptom", "fever", quote="I do not have a fever.")]
        pred = [_finding("p1", "symptom", "fever", quote="I have a fever.")]
        scores = evaluate_extraction(pred, gold)
        self.assertEqual(scores["f1"], 1.0)
        self.assertEqual(scores["evidence_precision"], 0.0)
        self.assertEqual(scores["value_in_quote_rate"], 1.0)

    def test_empty_lists_are_zero_not_one(self):
        scores = evaluate_extraction([], [])
        self.assertEqual(scores["precision"], 0.0)
        self.assertEqual(scores["recall"], 0.0)
        self.assertEqual(scores["f1"], 0.0)


class ContextMetricsTests(unittest.TestCase):
    def test_id_alignment_and_per_label_errors(self):
        gold = [
            _finding("f1", "diagnosis", "diabetes", assertion="affirmed", timing="current", subject="family"),
            _finding("f2", "diagnosis", "diabetes", assertion="negated", timing="current", subject="patient"),
        ]
        pred = [
            replace(gold[0], assertion="affirmed", timing="current", subject="family"),
            replace(gold[1], assertion="affirmed", timing="current", subject="patient"),
        ]
        scores = evaluate_context(pred, gold)
        self.assertEqual(scores["n"], 2.0)
        self.assertEqual(scores["subject_accuracy"], 1.0)
        self.assertEqual(scores["assertion_accuracy"], 0.5)
        self.assertEqual(scores["assertion_negated_errors"], 1.0)
        self.assertEqual(scores["assertion_negated_accuracy"], 0.0)
        self.assertEqual(scores["exact_context_accuracy"], 0.5)

    def test_missing_id_counts_as_error_extra_id_ignored(self):
        gold = [_finding("f1", "symptom", "cough", assertion="affirmed", timing="current", subject="patient")]
        extra = _finding("other", "symptom", "fever", assertion="negated", timing="current", subject="patient")
        scores = evaluate_context([extra], gold)
        self.assertEqual(scores["matched_n"], 0.0)
        self.assertEqual(scores["assertion_accuracy"], 0.0)
        self.assertEqual(scores["exact_context_accuracy"], 0.0)

    def test_integrated_matches_mentions_not_ids(self):
        gold = [_finding("gold", "symptom", "cough", assertion="affirmed", timing="current", subject="patient")]
        pred = [_finding("pred", "symptom", "cough", assertion="affirmed", timing="current", subject="patient")]
        scores = evaluate_integrated_context(pred, gold)
        self.assertEqual(scores["exact_context_accuracy"], 1.0)
        self.assertEqual(scores["extraction_f1"], 1.0)

    def test_fields_placeholder_remains(self):
        with self.assertRaises(NotImplementedError):
            evaluate_fields({}, {})


if __name__ == "__main__":
    unittest.main()
