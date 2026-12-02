"""A extraction -> B context/validation -> full-form mapping contracts."""
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from claim_app.context import resolve_context
from claim_app.extraction import extract_information
from claim_app.pipeline import run_pipeline
from claim_app.schema import Evidence, Finding, Turn
from claim_app.validation import validate_extraction
from evaluation.metrics import evaluate_context


def mention(id_, category, value, text, start=None):
    start = text.index(value) if start is None else start
    return Finding(id_, category, value, [Evidence("t1", text, start, start + len(value))])


class IntegrationTests(unittest.TestCase):
    def test_context_metrics_include_expanded_subject_labels(self):
        item = Finding("f1", "insured_name", "Taylor", [], "affirmed", "current", "insured")
        scores = evaluate_context([item], [item])
        self.assertEqual(scores["subject_insured_n"], 1.0)
        self.assertEqual(scores["subject_insured_accuracy"], 1.0)

    def test_real_a_adapter_to_b_rules_and_full_form_pipeline(self):
        text = "My name is Alex Sample. I have a cough, but I do not have a fever."
        backend = Mock()
        backend.predict.return_value = [
            (text.index(value), text.index(value) + len(value), f"B-{category}")
            for value, category in [("Alex Sample", "patient_name"), ("cough", "symptom"), ("fever", "symptom")]
        ]
        with patch.dict(os.environ, {"CLAIM_CONTEXT_BACKEND": "rules"}), patch(
            "claim_app.extraction._load_backend", return_value=backend
        ):
            result = run_pipeline("Patient: " + text)
        self.assertEqual([f.assertion for f in result.findings], ["affirmed", "affirmed", "negated"])
        self.assertEqual([f.subject for f in result.findings], ["patient"] * 3)
        fields = {f.key: f for f in result.fields}
        self.assertEqual(fields["patient_name"].value, "Alex Sample")
        self.assertEqual(len(fields), 205)
        self.assertEqual(fields["diagnosis_code"].value, "")
        self.assertFalse(result.issues)

    def test_repeated_family_patient_mentions_use_offsets(self):
        text = "My father has diabetes. I do not have diabetes."
        findings = [mention("family", "diagnosis", "diabetes", text),
                    mention("patient", "diagnosis", "diabetes", text, text.rindex("diabetes"))]
        with patch.dict(os.environ, {"CLAIM_CONTEXT_BACKEND": "rules"}):
            result = resolve_context([Turn("t1", "patient", text)], findings)
        self.assertEqual([(f.assertion, f.subject) for f in result], [("affirmed", "family"), ("negated", "patient")])
        self.assertFalse(validate_extraction([Turn("t1", "patient", text)], result))

    def test_repeated_legacy_mentions_without_offsets_abstain(self):
        text = "My father has diabetes. I do not have diabetes."
        f = Finding("f1", "diagnosis", "diabetes", [Evidence("t1", text)])
        with patch.dict(os.environ, {"CLAIM_CONTEXT_BACKEND": "rules"}):
            result = resolve_context([Turn("t1", "patient", text)], [f])
        self.assertEqual((result[0].assertion, result[0].timing, result[0].subject), ("uncertain", "unknown", "unknown"))

    def test_expanded_form_roles_are_validated_and_mapped(self):
        text = "The insured name is Taylor Example. Provider NPI is 1234567890."
        findings = [mention("insured", "insured_name", "Taylor Example", text),
                    mention("npi", "provider_npi", "1234567890", text)]
        with patch.dict(os.environ, {"CLAIM_CONTEXT_BACKEND": "rules"}), patch(
            "claim_app.pipeline.extract_information", return_value=findings
        ):
            result = run_pipeline("Doctor: " + text)
        self.assertEqual([f.subject for f in result.findings], ["insured", "provider"])
        self.assertFalse(result.issues)
        fields = {f.key: f for f in result.fields}
        self.assertEqual(fields["insured_name"].value, "Taylor Example")
        self.assertEqual(fields["provider_npi"].value, "1234567890")

    def test_invalid_offsets_block_mapping(self):
        text = "Alex has a cough."
        f = Finding("f1", "patient_name", "Alex", [Evidence("t1", text, 5, 8)], "affirmed", "current", "patient")
        self.assertTrue(any(i.kind == "unsupported" for i in validate_extraction([Turn("t1", "patient", text)], [f])))

    def test_quote_cannot_borrow_support_from_unquoted_parts(self):
        text = "I have a cough. No fever."
        f = Finding("f1", "symptom", "cough", [Evidence("t1", "No fever.")], "affirmed", "current", "patient")
        self.assertTrue(any(i.kind == "unsupported" for i in validate_extraction([Turn("t1", "patient", text)], [f])))

    def test_past_and_current_assertions_are_not_false_conflicts(self):
        turns = [Turn("t1", "patient", "I had asthma as a child."), Turn("t2", "patient", "I do not have asthma.")]
        findings = [Finding("past", "diagnosis", "asthma", [Evidence("t1", turns[0].text)], "affirmed", "historical", "patient"),
                    Finding("now", "diagnosis", "asthma", [Evidence("t2", turns[1].text)], "negated", "current", "patient")]
        self.assertFalse(validate_extraction(turns, findings))

    def test_distilbert_heads_keep_legacy_label_order_and_get_local_context(self):
        text = "I have a cough, but I do not have a fever."
        findings = [mention("symptom", "symptom", "cough", text),
                    Finding("insured", "insured_name", "Taylor", [Evidence("t2", "Insured is Taylor.", 11, 17)])]
        turns = [Turn("t1", "patient", text), Turn("t2", "doctor", "Insured is Taylor.")]
        bundle = {"assertion": ("assertion", None, ("affirmed", "negated", "uncertain")),
                  "timing": ("timing", None, ("current", "historical", "planned", "unknown")),
                  "subject": ("subject", None, ("patient", "family", "other", "unknown"))}
        captured = []
        def predict(model, tokenizer, texts, device):
            captured.extend(texts)
            return [0] * len(texts)
        with patch.dict(os.environ, {"CLAIM_CONTEXT_BACKEND": "distilbert"}), patch(
            "claim_app.context._load_distilbert_bundle", return_value=(bundle, "cpu")
        ), patch.dict(sys.modules, {"claim_app.distilbert": SimpleNamespace(predict_label_ids=predict)}):
            assessed = resolve_context(turns, findings)
        self.assertEqual([f.id for f in assessed], ["symptom", "insured"])
        self.assertEqual([f.subject for f in assessed], ["patient", "insured"])
        self.assertTrue(captured)
        self.assertTrue(all("fever" not in item for item in captured))


if __name__ == "__main__":
    unittest.main()
