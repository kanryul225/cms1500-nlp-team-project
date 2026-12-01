import unittest

from claim_app.mapping import map_to_form
from claim_app.pipeline import run_pipeline
from claim_app.preprocess import preprocess_transcript
from claim_app.schema import Evidence, Finding
from claim_app.validation import validate_extraction


class ContractTests(unittest.TestCase):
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
        self.assertEqual(fields[0].value, "")
        self.assertEqual(issues[0].kind, "conflict")

    def test_unknown_context_does_not_fill(self):
        fields, _ = map_to_form([Finding("f1", "patient_name", "Alex", [])], set())
        self.assertTrue(all(not f.value for f in fields))

    def test_pipeline_does_not_invent_findings(self):
        with self.assertRaises(NotImplementedError):
            run_pipeline("Patient: My name is Alex Example.")

if __name__ == "__main__":
    unittest.main()
