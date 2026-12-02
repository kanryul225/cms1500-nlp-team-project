"""Full-form contracts, abstention, explicit associations, and provenance."""
import unittest
from unittest.mock import patch

from claim_app.form_fields import FIELD_DEFINITIONS, RESERVED_BOXES
from claim_app.mapping import map_to_form
from claim_app.pipeline import run_pipeline
from claim_app.schema import Evidence, Finding, Turn
from claim_app.validation import validate_extraction


def finding(category, value, **kwargs):
    defaults = dict(id="f1", category=category, value=value,
                    evidence=[Evidence("t1", value)], assertion="affirmed",
                    timing="current", subject="patient")
    defaults.update(kwargs)
    return Finding(**defaults)


def mapped(findings):
    fields, issues = map_to_form(findings, set())
    return {field.key: field for field in fields}, issues


class FullFormTests(unittest.TestCase):
    def test_catalog_has_unique_keys_and_all_nonreserved_boxes(self):
        boxes = {d.box for d in FIELD_DEFINITIONS}
        expected = {str(i) for i in range(1, 34)} - {"8", "9", "10", "11", "24", "30"}
        expected |= {"1a", "9", "9a", "9d", "10a", "10b", "10c", "10d", "11", "11a", "11b", "11c", "11d", "17a", "17b", "32a", "32b", "33a", "33b"}
        expected |= {f"24{letter}" for letter in "ABCDEFGHIJ"}
        self.assertTrue(expected <= boxes, expected - boxes)
        self.assertFalse(set(RESERVED_BOXES) & boxes)
        self.assertEqual(len(FIELD_DEFINITIONS), len({d.key for d in FIELD_DEFINITIONS}))

    def test_empty_input_leaves_every_field_blank_without_boolean_defaults(self):
        fields, issues = mapped([])
        self.assertTrue(all(f.value == "" and f.status == "missing" for f in fields.values()))
        self.assertEqual(fields["auto_accident"].value, "")
        self.assertFalse(issues)

    def test_all_twelve_diagnoses_and_six_service_lines_are_separate(self):
        self.assertEqual({d.diagnosis_slot for d in FIELD_DEFINITIONS if d.diagnosis_slot}, set("ABCDEFGHIJKL"))
        for category in ("service_date", "procedure_code", "charge", "diagnosis_pointer"):
            self.assertEqual({d.service_line for d in FIELD_DEFINITIONS if d.category == category}, set(range(1, 7)))

    def test_explicit_no_is_not_treated_as_missing(self):
        fields, issues = mapped([finding("auto_accident", "No", assertion="negated")])
        self.assertEqual(fields["auto_accident"].value, "No")
        self.assertEqual(fields["auto_accident"].status, "suggested")
        self.assertFalse(issues)

    def test_uncertain_and_conflicting_values_require_review(self):
        fields, issues = mapped([finding("auto_accident", "Yes", assertion="uncertain")])
        self.assertEqual(fields["auto_accident"].value, "")
        self.assertEqual(fields["auto_accident"].status, "review_required")
        fields, issues = mapped([finding("patient_name", "Alex"), finding("patient_name", "Sam", id="f2")])
        self.assertEqual(fields["patient_name"].value, "")
        self.assertEqual(fields["patient_name"].source_ids, ["f1", "f2"])
        self.assertEqual(issues[0].kind, "conflict")

    def test_historical_event_date_is_accepted_but_planned_service_is_not(self):
        fields, _ = mapped([finding("illness_date", "11/20/2026", timing="historical"),
                            finding("service_date", "2026-12-01", id="f2", service_line=1, timing="planned")])
        self.assertEqual(fields["illness_date"].value, "2026-11-20")
        self.assertEqual(fields["service_date"].value, "")
        self.assertEqual(fields["service_date"].status, "review_required")

    def test_provider_and_insured_details_do_not_fill_patient_fields(self):
        fields, _ = mapped([finding("insured_name", "Taylor", subject="insured"),
                            finding("patient_name", "Taylor", id="f2", subject="family"),
                            finding("provider_npi", "1234567890", id="f3", subject="provider")])
        self.assertEqual(fields["insured_name"].value, "Taylor")
        self.assertEqual(fields["patient_name"].value, "")
        self.assertEqual(fields["provider_npi"].value, "1234567890")

    def test_signatures_and_signature_dates_never_autofill(self):
        for definition in FIELD_DEFINITIONS:
            if not definition.manual_only:
                continue
            fields, issues = mapped([finding(definition.category, "2026-11-23" if definition.kind == "date" else "Signature on File", subject=definition.subjects[0])])
            self.assertEqual(fields[definition.key].value, "")
            self.assertEqual(issues[0].kind, "manual_only")

    def test_service_rows_do_not_overwrite_each_other(self):
        fields, issues = mapped([finding("charge", "50", service_line=1),
                                 finding("charge", "125.50", id="f2", service_line=6)])
        self.assertEqual(fields["charge"].value, "50.00")
        self.assertEqual(fields["charge_6"].value, "125.50")
        self.assertEqual(fields["charge_2"].value, "")
        self.assertFalse(issues)

    def test_missing_row_or_slot_is_not_guessed(self):
        fields, issues = mapped([finding("service_date", "2026-11-23"),
                                 finding("diagnosis_code", "J06.9", id="f2")])
        self.assertTrue(all(not f.value for f in fields.values()))
        self.assertEqual([i.kind for i in issues], ["association_missing", "association_missing"])

    def test_codes_require_explicit_code_evidence_not_just_a_diagnosis(self):
        fields, issues = mapped([finding("diagnosis", "upper respiratory infection"),
                                 finding("diagnosis_code", "J06.9", id="f2", diagnosis_slot="A",
                                         evidence=[Evidence("t1", "upper respiratory infection")])])
        self.assertEqual(fields["diagnosis_code"].value, "")
        self.assertEqual(issues[0].kind, "unsupported_code")
        fields, issues = mapped([finding("diagnosis_code", "upper respiratory infection", diagnosis_slot="A")])
        self.assertEqual(issues[0].kind, "invalid_format")

    def test_pointer_uses_populated_slots_and_keeps_letters(self):
        fields, issues = mapped([finding("diagnosis_code", "J06.9", diagnosis_slot="B"),
                                 finding("diagnosis_pointer", "B", id="f2", service_line=2)])
        self.assertEqual(fields["diagnosis_code_b"].value, "J06.9")
        self.assertEqual(fields["diagnosis_pointer_2"].value, "B")
        self.assertFalse(issues)
        fields, issues = mapped([finding("diagnosis_pointer", "A", service_line=1)])
        self.assertEqual(fields["diagnosis_pointer"].value, "")
        self.assertEqual(issues[0].kind, "unresolved_pointer")

    def test_invalid_values_remain_blank(self):
        for category, value, extra in [
            ("birth_date", "2026-02-30", {}),
            ("birth_date", "yesterday", {}),
            ("charge", "-20", {"service_line": 1}),
            ("charge", "NaN", {"service_line": 1}),
            ("charge", "1.234", {"service_line": 1}),
            ("auto_accident", "unknown", {}),
            ("provider_npi", "123", {"subject": "provider"}),
        ]:
            with self.subTest(category=category, value=value):
                fields, issues = mapped([finding(category, value, **extra)])
                self.assertTrue(all(not f.value for f in fields.values()))
                self.assertEqual(issues[0].kind, "invalid_format")

    def test_validation_rejects_invalid_categories_and_associations(self):
        for item in [finding("invented_field", "x"),
                     finding("charge", "10", service_line=7),
                     finding("charge", "10", service_line=True),
                     finding("diagnosis_code", "J06.9", diagnosis_slot="M"),
                     finding("patient_name", "Alex", service_line=1)]:
            turns = [Turn("t1", "patient", item.value)]
            issues = validate_extraction(turns, [item])
            self.assertTrue(issues)
            fields, _ = map_to_form([item], {i.target for i in issues})
            self.assertTrue(all(not f.value for f in fields))

    def test_model_pipeline_accepts_new_categories_without_real_api_calls(self):
        f = finding("insured_name", "Taylor", subject="insured")
        with patch("claim_app.pipeline.extract_information", return_value=[f]), patch(
            "claim_app.pipeline.resolve_context", side_effect=lambda turns, findings: findings
        ):
            result = run_pipeline("Patient: Taylor")
        fields = {f.key: f for f in result.fields}
        self.assertEqual(fields["insured_name"].value, "Taylor")
        self.assertEqual(fields["patient_name"].value, "")
        self.assertEqual(len(fields), len(FIELD_DEFINITIONS))
        self.assertFalse(result.issues)


if __name__ == "__main__":
    unittest.main()
