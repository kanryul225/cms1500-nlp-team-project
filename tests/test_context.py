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

    def test_month_may_is_not_an_uncertain_cue(self):
        text = "My birth date is May 22, 1952."
        findings = [
            Finding("f1", "birth_date", "May 22, 1952",
                    [Evidence("t1", text, text.index("May 22, 1952"), text.index("May 22, 1952") + len("May 22, 1952"))]),
        ]
        assessed = resolve_context([Turn("t1", "patient", text)], findings)
        self.assertEqual(assessed[0].assertion, "affirmed")
        maybe = resolve_context(
            [Turn("t1", "doctor", "We may perform a chest X-ray next week.")],
            [Finding("f1", "procedure", "chest X-ray",
                     [Evidence("t1", "We may perform a chest X-ray next week.")])],
        )
        self.assertEqual(maybe[0].assertion, "uncertain")

    def test_ordering_provider_is_not_planned(self):
        text = "The ordering provider is Dr. Tomas Rivera. Ordering provider NPI is 1472583690."
        findings = [
            Finding("f1", "referring_provider_name", "Dr. Tomas Rivera",
                    [Evidence("t1", text, text.index("Dr. Tomas Rivera"),
                              text.index("Dr. Tomas Rivera") + len("Dr. Tomas Rivera"))]),
            Finding("f2", "referring_provider_npi", "1472583690",
                    [Evidence("t1", text, text.index("1472583690"), text.index("1472583690") + 10)]),
        ]
        assessed = {item.id: item for item in resolve_context([Turn("t1", "doctor", text)], findings)}
        self.assertEqual(assessed["f1"].timing, "current")
        self.assertEqual(assessed["f2"].timing, "current")
        ordered = resolve_context(
            [Turn("t1", "doctor", "We are ordering a chest X-ray.")],
            [Finding("f1", "procedure", "chest X-ray",
                     [Evidence("t1", "We are ordering a chest X-ray.")])],
        )
        self.assertEqual(ordered[0].timing, "planned")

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
    def test_labeled_examples_keep_conversations_in_one_split(self):
        rows = handwritten_context_examples()
        self.assertGreaterEqual(len(rows), 200)
        self.assertEqual({ex["split"] for ex in rows}, {"train", "validation", "test"})
        self.assertGreaterEqual(sum(ex["split"] == "train" for ex in rows), 100)
        self.assertGreaterEqual(sum(ex["split"] == "validation" for ex in rows), 20)
        self.assertGreaterEqual(sum(ex["split"] == "test" for ex in rows), 20)
        quotes = [ex["quote"] for ex in rows]
        self.assertEqual(len(quotes), len(set(quotes)))
        ids = [ex["id"] for ex in rows]
        self.assertEqual(len(ids), len(set(ids)))
        by_conversation = {}
        for ex in rows:
            by_conversation.setdefault(ex["conversation_id"], set()).add(ex["split"])
        self.assertTrue(all(len(splits) == 1 for splits in by_conversation.values()))


if __name__ == "__main__":
    unittest.main()
