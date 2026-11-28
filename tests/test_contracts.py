import unittest

from claim_app.demo import SAMPLE_TRANSCRIPT
from claim_app.extraction import ExtractionError
from claim_app.mapping import map_to_form
from claim_app.pipeline import run_pipeline
from claim_app.preprocess import preprocess_transcript
from claim_app.schema import Evidence, Finding
from claim_app.validation import validate_extraction


class ContractTests(unittest.TestCase):
    def test_demo_keeps_unsupported_fields_empty(self):
        result = run_pipeline(SAMPLE_TRANSCRIPT, mode="demo")
        values = {f.key: f.value for f in result.fields}
        self.assertEqual(values["patient_name"], "Alex Example")
        self.assertEqual(values["diagnosis_code"], "")
        self.assertEqual(values["procedure_code"], "")
        self.assertEqual(values["birth_date"], "")
        self.assertFalse(result.issues)

    def test_demo_rejects_arbitrary_input(self):
        with self.assertRaises(ValueError):
            run_pipeline("Patient: My name is Someone Else.", mode="demo")

    def test_unsupported_evidence_blocks_mapping(self):
        turns = preprocess_transcript("Patient: My name is Alex.")
        findings = [Finding("f1", "patient_name", "Invented", [Evidence("t1", "not in transcript")], "affirmed", "current", "patient")]
        issues = validate_extraction(turns, findings)
        fields, _ = map_to_form(findings, {i.target for i in issues})
        self.assertTrue(issues)
        self.assertTrue(all(not f.value for f in fields))

    def test_conflicting_names_require_review(self):
        findings = [Finding(f"f{i}", "patient_name", name, [], "affirmed", "current", "patient") for i, name in enumerate(["Alex", "Sam"])]
        fields, issues = map_to_form(findings, set())
        self.assertEqual(next(f for f in fields if f.key == "patient_name").value, "")
        self.assertEqual(issues[0].kind, "conflict")

    def test_unknown_context_does_not_fill(self):
        fields, _ = map_to_form([Finding("f1", "patient_name", "Alex", [])], set())
        self.assertTrue(all(not f.value for f in fields))

    def test_model_mode_does_not_fall_back_to_demo(self):
        from unittest.mock import patch
        with patch("claim_app.pipeline.extract_information", side_effect=ExtractionError("Controlled model failure")):
            with self.assertRaises(ExtractionError):
                run_pipeline(SAMPLE_TRANSCRIPT)


if __name__ == "__main__":
    unittest.main()
