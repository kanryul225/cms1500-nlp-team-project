import unittest

from claim_app.mapping import map_to_form
from claim_app.preprocess import preprocess_transcript
from claim_app.schema import Evidence, Finding
from claim_app.validation import validate_extraction
from evaluation.metrics import evaluate_unsupported_detection


class SemanticValidationTests(unittest.TestCase):
    def test_negated_mention_is_not_blocked(self):
        turns = preprocess_transcript("Patient: I do not have a fever.")
        findings = [
            Finding(
                "f1",
                "symptom",
                "fever",
                [Evidence("t1", "I do not have a fever.")],
                "negated",
                "current",
                "patient",
            )
        ]
        issues = validate_extraction(turns, findings)
        self.assertFalse(issues)
        fields, _ = map_to_form(findings, {issue.target for issue in issues})
        self.assertTrue(all(not field.value for field in fields))

    def test_invented_value_is_unsupported(self):
        turns = preprocess_transcript("Patient: I do not have a fever.")
        findings = [
            Finding(
                "f1",
                "diagnosis",
                "pneumonia",
                [Evidence("t1", "I do not have a fever.")],
                "affirmed",
                "current",
                "patient",
            )
        ]
        issues = validate_extraction(turns, findings)
        self.assertTrue(any(issue.kind == "unsupported" for issue in issues))
        fields, _ = map_to_form(findings, {issue.target for issue in issues})
        self.assertTrue(all(not field.value for field in fields))

    def test_conflicting_assertions_require_review(self):
        turns = preprocess_transcript("Patient: I have diabetes. I do not have diabetes.")
        findings = [
            Finding(
                "f1",
                "diagnosis",
                "diabetes",
                [Evidence("t1", "I have diabetes.")],
                "affirmed",
                "current",
                "patient",
            ),
            Finding(
                "f2",
                "diagnosis",
                "diabetes",
                [Evidence("t1", "I do not have diabetes.")],
                "negated",
                "current",
                "patient",
            ),
        ]
        issues = validate_extraction(turns, findings)
        conflict_ids = {issue.target for issue in issues if issue.kind == "conflict"}
        self.assertEqual(conflict_ids, {"f1", "f2"})

    def test_family_and_patient_mentions_are_not_conflicts(self):
        turns = preprocess_transcript("Patient: My father has diabetes. I do not have diabetes.")
        findings = [
            Finding(
                "f1",
                "diagnosis",
                "diabetes",
                [Evidence("t1", "My father has diabetes.")],
                "affirmed",
                "current",
                "family",
            ),
            Finding(
                "f2",
                "diagnosis",
                "diabetes",
                [Evidence("t1", "I do not have diabetes.")],
                "negated",
                "current",
                "patient",
            ),
        ]
        issues = validate_extraction(turns, findings)
        self.assertFalse(any(issue.kind == "conflict" for issue in issues))

    def test_unsupported_detection_metrics(self):
        turns = preprocess_transcript("Patient: I have a cough.")
        supported = Finding(
            "ok",
            "symptom",
            "cough",
            [Evidence("t1", "I have a cough.")],
            "affirmed",
            "current",
            "patient",
        )
        fake = Finding(
            "bad",
            "diagnosis",
            "invented-unrelated-condition",
            [Evidence("t1", "I have a cough.")],
            "affirmed",
            "current",
            "patient",
        )
        issues = validate_extraction(turns, [supported, fake])
        scores = evaluate_unsupported_detection(
            issues, {"bad"}, {supported.id, fake.id}
        )
        self.assertEqual(scores["recall"], 1.0)
        self.assertEqual(scores["precision"], 1.0)
        self.assertEqual(scores["supported_rejection_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
