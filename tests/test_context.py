import os
import unittest

from claim_app.context import resolve_context
from claim_app.context_data import handwritten_context_examples
from claim_app.schema import Evidence, Finding, Turn


class ContextResolutionTests(unittest.TestCase):
    def setUp(self):
        self._backend = os.environ.get("CLAIM_CONTEXT_BACKEND")
        self._ckpt = os.environ.get("CLAIM_CONTEXT_CHECKPOINT_DIR")
        os.environ["CLAIM_CONTEXT_BACKEND"] = "rules"

    def tearDown(self):
        if self._backend is None:
            os.environ.pop("CLAIM_CONTEXT_BACKEND", None)
        else:
            os.environ["CLAIM_CONTEXT_BACKEND"] = self._backend
        if self._ckpt is None:
            os.environ.pop("CLAIM_CONTEXT_CHECKPOINT_DIR", None)
        else:
            os.environ["CLAIM_CONTEXT_CHECKPOINT_DIR"] = self._ckpt

    def test_preserves_ids_and_does_not_add_findings(self):
        turns = [
            Turn("t1", "patient", "My father has diabetes. I do not have diabetes."),
        ]
        findings = [
            Finding("f1", "diagnosis", "diabetes", [Evidence("t1", "My father has diabetes.")]),
            Finding("f2", "diagnosis", "diabetes", [Evidence("t1", "I do not have diabetes.")]),
        ]
        assessed = resolve_context(turns, findings)
        self.assertEqual([item.id for item in assessed], ["f1", "f2"])
        self.assertEqual([item.value for item in assessed], ["diabetes", "diabetes"])

    def test_family_vs_negated_patient_diabetes(self):
        turns = [
            Turn("t1", "patient", "My father has diabetes. I do not have diabetes."),
        ]
        findings = [
            Finding("f1", "diagnosis", "diabetes", [Evidence("t1", "My father has diabetes.")]),
            Finding("f2", "diagnosis", "diabetes", [Evidence("t1", "I do not have diabetes.")]),
        ]
        assessed = {item.id: item for item in resolve_context(turns, findings)}
        self.assertEqual(assessed["f1"].assertion, "affirmed")
        self.assertEqual(assessed["f1"].subject, "family")
        self.assertEqual(assessed["f2"].assertion, "negated")
        self.assertEqual(assessed["f2"].subject, "patient")
        self.assertEqual(assessed["f2"].timing, "current")

    def test_historical_and_other_subject(self):
        turns = [
            Turn("t1", "patient", "I had asthma as a child."),
            Turn("t2", "patient", "My neighbor has a headache."),
        ]
        findings = [
            Finding("f1", "diagnosis", "asthma", [Evidence("t1", "I had asthma as a child.")]),
            Finding("f2", "symptom", "headache", [Evidence("t2", "My neighbor has a headache.")]),
        ]
        assessed = {item.id: item for item in resolve_context(turns, findings)}
        self.assertEqual(assessed["f1"].timing, "historical")
        self.assertEqual(assessed["f1"].subject, "patient")
        self.assertEqual(assessed["f2"].subject, "other")

    def test_empty_findings(self):
        self.assertEqual(resolve_context([Turn("t1", "patient", "Hello.")], []), [])

    def test_distilbert_backend_requires_checkpoints(self):
        os.environ["CLAIM_CONTEXT_BACKEND"] = "distilbert"
        os.environ["CLAIM_CONTEXT_CHECKPOINT_DIR"] = "/tmp/missing-context-ckpts"
        with self.assertRaises(FileNotFoundError):
            resolve_context(
                [Turn("t1", "patient", "I have a cough.")],
                [Finding("f1", "symptom", "cough", [Evidence("t1", "I have a cough.")])],
            )


class HandwrittenContextDataTests(unittest.TestCase):
    def test_two_hundred_examples_without_quote_leakage(self):
        rows = handwritten_context_examples()
        self.assertEqual(len(rows), 200)
        self.assertEqual({ex["split"] for ex in rows}, {"dev", "heldout"})
        self.assertEqual(sum(ex["split"] == "dev" for ex in rows), 160)
        self.assertEqual(sum(ex["split"] == "heldout" for ex in rows), 40)
        dev_quotes = {ex["quote"] for ex in rows if ex["split"] == "dev"}
        held_quotes = {ex["quote"] for ex in rows if ex["split"] == "heldout"}
        self.assertFalse(dev_quotes & held_quotes)


if __name__ == "__main__":
    unittest.main()
