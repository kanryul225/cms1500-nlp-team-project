"""Admin-span NER corpus and optional second extractor, without requiring a trained head."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from claim_app.extraction import extract_admin_information
from claim_app.ner_data import load_annotations, make_labels
from claim_app.pipeline import run_pipeline
from claim_app.schema import Evidence, Finding, Turn
from scripts.build_admin_ner import generate


class AdminNerCorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.root = Path(cls.directory.name) / "admin_ner"
        generate(cls.root, counts=(40, 12, 12), seed=7, quiet=True)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_splits_are_disjoint_and_use_admin_labels(self):
        rows = {split: load_annotations(str(self.root / f"ner_{split}.jsonl")) for split in ("train", "validation", "test")}
        self.assertFalse({r["id"] for r in rows["train"]} & {r["id"] for r in rows["validation"]})
        self.assertFalse({r["text"] for r in rows["train"]} & {r["text"] for r in rows["test"]})
        labels = make_labels(rows["train"])
        self.assertEqual(labels[0], "O")
        for needed in ("insured_id", "plan_name", "payer_name", "patient_phone",
                       "referring_provider_npi", "procedure_code", "unable_work_from"):
            self.assertIn(f"B-{needed}", labels)
            self.assertIn(f"I-{needed}", labels)
        self.assertNotIn("B-patient_name", labels)

    def test_spans_match_source_text(self):
        for record in load_annotations(str(self.root / "ner_train.jsonl")):
            for entity in record["entities"]:
                span = record["text"][entity["start"]:entity["end"]]
                self.assertEqual(span, span.strip())


class AdminExtractorTests(unittest.TestCase):
    def test_missing_admin_checkpoint_is_a_noop(self):
        with patch.dict(os.environ, {"NLP_ADMIN_MODEL_PATH": ""}):
            self.assertEqual(extract_admin_information([Turn("t1", "patient", "My member ID is ABC12345.")]), [])

    def test_admin_findings_get_unique_ids(self):
        text = "Insurer ID is BCBS882341."
        start = text.index("BCBS882341")
        backend = Mock()
        backend.predict.return_value = [(start, start + 10, "B-insured_id")]
        findings = extract_admin_information([Turn("t1", "patient", text)], backend=backend)
        self.assertEqual([f.id for f in findings], ["admin_f1"])
        self.assertEqual(findings[0].value, "BCBS882341")

    def test_pipeline_merges_admin_findings_without_replacing_clinical_ner(self):
        text = "My name is Alex Sample. Insurer ID is BCBS882341."
        name_start = text.index("Alex Sample")
        id_start = text.index("BCBS882341")
        clinical = [Finding("f1", "patient_name", "Alex Sample",
                            [Evidence("t1", text, name_start, name_start + 11)])]
        admin = [Finding("admin_f1", "insured_id", "BCBS882341",
                         [Evidence("t1", text, id_start, id_start + 10)])]
        with patch.dict(os.environ, {"CLAIM_CONTEXT_BACKEND": "rules"}), patch(
                "claim_app.pipeline.extract_information", return_value=clinical), patch(
                "claim_app.pipeline.extract_admin_information", return_value=admin):
            result = run_pipeline("Patient: " + text)
        fields = {f.key: f.value for f in result.fields}
        self.assertEqual(fields["patient_name"], "Alex Sample")
        self.assertEqual(fields["insured_id"], "BCBS882341")
        self.assertEqual({f.id for f in result.findings}, {"f1", "admin_f1"})


@unittest.skipUnless(
    Path("models/bert-admin-ner/config.json").is_file(),
    "admin NER checkpoint is not trained",
)
class TrainedAdminNerTests(unittest.TestCase):
    def test_admin_head_labels_member_id(self):
        text = "Insurer ID is BCBS00021. Policy number is GRP-21."
        with patch.dict(os.environ, {"NLP_ADMIN_MODEL_PATH": "models/bert-admin-ner"}):
            findings = extract_admin_information([Turn("t1", "patient", text)])
        self.assertTrue(any(f.category == "insured_id" and f.value == "BCBS00021" for f in findings))
        self.assertTrue(any(f.category == "policy_group_number" and f.value == "GRP-21" for f in findings))
