"""Human-confirmed suggestions: rules, conversation patterns, code retrieval."""
import os
import unittest
from unittest.mock import patch

from claim_app.editor import apply_edits
from claim_app.mapping import map_to_form
from claim_app.schema import Evidence, Finding, PipelineResult, Turn
from claim_app.suggestions import build_suggestions


def setUpModule():
    global _previous_backend
    _previous_backend = os.environ.get("CLAIM_CONTEXT_BACKEND")
    os.environ["CLAIM_CONTEXT_BACKEND"] = "rules"


def tearDownModule():
    if _previous_backend is None:
        os.environ.pop("CLAIM_CONTEXT_BACKEND", None)
    else:
        os.environ["CLAIM_CONTEXT_BACKEND"] = _previous_backend


def make_result(turns=(), findings=(), filled=None):
    fields, _ = map_to_form([], set())
    for item in fields:
        if filled and item.key in filled:
            item.value = filled[item.key]
    return PipelineResult(list(turns), list(findings), [], fields, [], "model")


def finding(id, category, value, assertion="affirmed", timing="current", subject="patient"):
    return Finding(id, category, value, [Evidence("t1", f"Patient: {value}.")],
                   assertion, timing, subject)


def by_key(suggestions):
    return {s.field_key: s for s in suggestions}


class RuleSuggestions(unittest.TestCase):
    def test_deterministic_rules(self):
        result = make_result(filled={
            "diagnosis_code": "J45.909", "illness_date": "2026-11-02",
            "service_date": "2026-11-02", "tax_id": "12-3456789",
            "patient_name": "Alex Sample", "insured_name": "ALEX SAMPLE",
            "sex": "M", "birth_date": "1990-08-24",
        })
        keyed = by_key(build_suggestions(result)[0])
        self.assertEqual(keyed["icd_indicator"].value, "0")
        self.assertEqual(keyed["illness_date_qualifier"].value, "431")
        self.assertEqual(keyed["units"].value, "1")
        self.assertEqual(keyed["service_end_date"].value, "2026-11-02")
        self.assertEqual(keyed["tax_id_type"].value, "EIN")
        self.assertEqual(keyed["patient_relationship"].value, "Self")
        self.assertEqual(keyed["insured_sex"].value, "M")
        self.assertEqual(keyed["insured_birth_date"].value, "1990-08-24")

    def test_box1_from_program_payer_name(self):
        result = make_result(filled={"payer_name": "Medicare"})
        self.assertEqual(by_key(build_suggestions(result)[0])["insurance_type"].value, "Medicare")
        self.assertNotIn("insurance_type", by_key(build_suggestions(
            make_result(filled={"payer_name": "Blue Cross Blue Shield"}))[0]))

    def test_no_rules_without_their_triggers(self):
        keyed = by_key(build_suggestions(make_result())[0])
        for key in ("icd_indicator", "illness_date_qualifier", "units", "tax_id_type",
                    "patient_relationship", "service_end_date"):
            self.assertNotIn(key, keyed)

    def test_pointer_targets_filled_slots_only(self):
        result = make_result(filled={"procedure_code": "G0008", "diagnosis_code": "J45.909",
                                     "diagnosis_code_c": "R05.9"})
        keyed = by_key(build_suggestions(result)[0])
        self.assertEqual(keyed["diagnosis_pointer"].value, "AC")


class ConversationSuggestions(unittest.TestCase):
    def test_ner_span_fields_are_not_regex_suggestions(self):
        result = make_result(turns=[
            Turn("t1", "Patient", "My phone number is 645-233-0059. Insurer ID is ABC12345."),
            Turn("t2", "Doctor", "The diagnosis code is J45.909. The procedure code is G0008."),
        ])
        keyed = by_key(build_suggestions(result)[0])
        for key in ("patient_phone", "insured_id", "diagnosis_code", "procedure_code"):
            self.assertNotIn(key, keyed)

    def test_place_of_service_needs_service_line_content(self):
        turns = [Turn("t1", "Patient", "It was an office visit.")]
        self.assertNotIn("place_of_service", by_key(build_suggestions(make_result(turns=turns))[0]))
        result = make_result(turns=turns, filled={"service_date": "2026-11-02"})
        self.assertEqual(by_key(build_suggestions(result)[0])["place_of_service"].value, "11")

    def test_emergency_indicator_from_conversation(self):
        turns = [Turn("t1", "Patient", "I went to the emergency room.")]
        self.assertNotIn("emergency", by_key(build_suggestions(make_result(turns=turns))[0]))
        keyed = by_key(build_suggestions(make_result(turns=turns,
                                                     filled={"service_date": "2026-12-03"}))[0])
        self.assertEqual(keyed["emergency"].value, "Yes")
        self.assertEqual(keyed["place_of_service"].value, "23")
        denied = make_result(turns=[Turn("t1", "Patient", "This was not an emergency.")],
                             filled={"service_date": "2026-12-03"})
        self.assertNotIn("emergency", by_key(build_suggestions(denied)[0]))

    def test_unplaced_service_date_is_suggested(self):
        result = make_result(findings=[finding("f1", "service_date", "December 3, 2026")])
        keyed = by_key(build_suggestions(result)[0])
        self.assertEqual(keyed["service_date"].value, "2026-12-03")
        self.assertEqual(keyed["service_end_date"].value, "2026-12-03")

    def test_associated_duplicate_or_ambiguous_dates_are_not_suggested(self):
        associated = finding("f1", "service_date", "December 3, 2026")
        associated.service_line = 1
        result = make_result(findings=[
            associated,
            finding("f2", "service_date", "December 4, 2026"),
            finding("f3", "service_date", "04/05/2026 or so"),
        ], filled={"service_date": "2026-12-04"})
        keyed = by_key(build_suggestions(result)[0])
        self.assertNotIn("service_date_2", keyed)
        self.assertNotIn("service_date_3", keyed)


class CodeSuggestions(unittest.TestCase):
    def test_diagnosis_retrieval_with_candidates(self):
        result = make_result(findings=[finding("f1", "symptom", "cough")])
        suggestions, candidates = build_suggestions(result)
        keyed = by_key(suggestions)
        self.assertEqual(keyed["diagnosis_code"].value, "R05.9")
        self.assertEqual([(c.finding_id, c.system, c.code) for c in candidates][:1],
                         [("f1", "ICD-10-CM", "R05.9")])

    def test_negated_family_planned_and_unknown_excluded(self):
        result = make_result(findings=[
            finding("f1", "symptom", "fever", assertion="negated"),
            finding("f2", "diagnosis", "asthma", subject="family"),
            finding("f3", "procedure", "flu shot", timing="planned"),
            finding("f4", "symptom", "cough", timing="unknown"),
        ])
        suggestions, candidates = build_suggestions(result)
        self.assertEqual(suggestions, [])
        self.assertEqual(candidates, [])

    def test_unmatched_procedure_yields_no_guess(self):
        result = make_result(findings=[finding("f1", "procedure", "chest X-ray")])
        self.assertNotIn("procedure_code", by_key(build_suggestions(result)[0]))

    def test_slots_skip_filled_and_explicit(self):
        result = make_result(findings=[finding("f1", "symptom", "cough")],
                             filled={"diagnosis_code": "E11.9"})
        keyed = by_key(build_suggestions(result)[0])
        self.assertEqual(keyed["diagnosis_code_b"].value, "R05.9")
        self.assertNotIn("diagnosis_code_c", keyed)

    def test_same_diagnosis_code_is_not_repeated_in_empty_slots(self):
        result = make_result(findings=[finding("f1", "symptom", "cough")],
                             filled={"diagnosis_code": "R05.9"})
        keyed = by_key(build_suggestions(result)[0])
        self.assertNotIn("diagnosis_code_b", keyed)
        self.assertFalse(any(key.startswith("diagnosis_code") and keyed[key].value == "R05.9"
                             for key in keyed))

    def test_selected_procedure_alternative_does_not_create_another_suggestion(self):
        result = make_result(findings=[finding("f1", "procedure", "flu shot")],
                             filled={"procedure_code": "G0008"})
        keyed = by_key(build_suggestions(result)[0])
        self.assertNotIn("procedure_code_2", keyed)


class InsurerAndBox10(unittest.TestCase):
    def test_self_copy_from_patient_not_insurer_spans(self):
        result = make_result(
            turns=[Turn("t1", "Patient",
                        "I am the insured. Insurance type is Group Health Plan. "
                        "Insured birth date is March 12, 1985.")],
            filled={"patient_name": "Jordan Lee", "sex": "F", "birth_date": "1985-03-12"},
        )
        keyed = by_key(build_suggestions(result)[0])
        self.assertNotIn("insurance_type", keyed)
        self.assertEqual(keyed["insured_name"].value, "Jordan Lee")
        self.assertEqual(keyed["insured_sex"].value, "F")
        self.assertEqual(keyed["insured_birth_date"].value, "1985-03-12")

    def test_box17_role_only_from_conversation(self):
        result = make_result(turns=[
            Turn("t1", "Patient", "I was unable to work from November 28, 2026 to December 5, 2026."),
            Turn("t2", "Doctor", "The referring provider is Dr. Priya Raman. Referring provider NPI is 1000001234."),
            Turn("t3", "Patient", "I was hospitalized from November 28, 2026 to December 2, 2026."),
        ])
        keyed = by_key(build_suggestions(result)[0])
        self.assertEqual(keyed["referring_provider_role"].value, "DN")
        for key in ("unable_work_from", "unable_work_to", "referring_provider_name",
                    "referring_provider_npi", "hospitalization_from", "hospitalization_to"):
            self.assertNotIn(key, keyed)

    def test_box10_negatives_and_auto_accident_state(self):
        no_result = make_result(turns=[Turn("t1", "Patient",
            "This is not work related and not an auto accident. This is not another accident.")])
        keyed = by_key(build_suggestions(no_result)[0])
        self.assertEqual(keyed["employment_related"].value, "No")
        self.assertEqual(keyed["auto_accident"].value, "No")
        self.assertEqual(keyed["other_accident"].value, "No")
        self.assertNotIn("auto_accident_state", keyed)
        denied = make_result(turns=[Turn("t1", "Patient", "I didnt have an auto accident.")])
        self.assertEqual(by_key(build_suggestions(denied)[0])["auto_accident"].value, "No")
        denied = make_result(turns=[Turn("t1", "Patient", "I deny any car accident.")])
        self.assertEqual(by_key(build_suggestions(denied)[0])["auto_accident"].value, "No")
        maybe = make_result(turns=[Turn("t1", "Patient", "It might have been a car accident.")])
        self.assertNotIn("auto_accident", by_key(build_suggestions(maybe)[0]))
        yes_result = make_result(turns=[Turn("t1", "Patient",
            "This was a car accident in Massachusetts.")])
        keyed = by_key(build_suggestions(yes_result)[0])
        self.assertEqual(keyed["auto_accident"].value, "Yes")
        self.assertEqual(keyed["auto_accident_state"].value, "MA")

    @patch("claim_app.suggestions.score_assertion", return_value="negated")
    def test_assertion_head_can_flip_box10_yes(self, scored):
        result = make_result(turns=[Turn("t1", "Patient", "I deny any car accident.")])
        self.assertEqual(by_key(build_suggestions(result)[0])["auto_accident"].value, "No")
        scored.assert_called()

    def test_self_copy_includes_box7_contact(self):
        result = make_result(
            turns=[Turn("t1", "Patient", "I am the insured.")],
            filled={
                "patient_name": "Harper Nguyen", "patient_address": "27 Wickenden Street",
                "patient_city": "Providence", "patient_state": "RI", "patient_zip": "02903",
                "patient_phone": "(401) 555-0144",
            },
        )
        keyed = by_key(build_suggestions(result)[0])
        self.assertEqual(keyed["insured_address"].value, "27 Wickenden Street")
        self.assertEqual(keyed["insured_city"].value, "Providence")
        self.assertEqual(keyed["insured_state"].value, "RI")
        self.assertEqual(keyed["insured_zip"].value, "02903")
        self.assertEqual(keyed["insured_phone"].value, "(401) 555-0144")


class DemoTwoServiceLine(unittest.TestCase):
    def test_demo_two_suggests_24d_then_24e(self):
        from claim_app.demos import DEMOS
        from claim_app.preprocess import preprocess_transcript
        text = DEMOS[1]["text"]
        result = make_result(
            turns=preprocess_transcript(text),
            findings=[finding("f1", "procedure", "flu shot"), finding("f2", "diagnosis", "immunization")],
        )
        keyed = by_key(build_suggestions(result)[0])
        self.assertEqual(keyed["procedure_code"].value, "G0008")
        self.assertEqual(keyed["diagnosis_code"].value, "Z23")
        result.fields = apply_edits(result.fields, {
            "procedure_code": "G0008", "diagnosis_code": "Z23",
        })
        keyed = by_key(build_suggestions(result)[0])
        self.assertEqual(keyed["diagnosis_pointer"].value, "A")
        self.assertNotIn("procedure_code", keyed)


class DemoFourFullTranscript(unittest.TestCase):
    def test_demo_four_suggests_every_conversation_field(self):
        from claim_app.demos import DEMOS
        from claim_app.preprocess import preprocess_transcript
        from claim_app.schema import Finding, Evidence

        text = DEMOS[3]["text"]
        result = make_result(turns=preprocess_transcript(text), findings=[
            Finding("f1", "service_date", "November 15, 2026",
                    [Evidence("t1", "The date of this visit is November 15, 2026.")],
                    "affirmed", "current", "patient"),
            Finding("f2", "diagnosis", "ankle sprain",
                    [Evidence("t2", "This is an ankle sprain.")],
                    "affirmed", "current", "patient"),
            Finding("f3", "procedure", "crutches",
                    [Evidence("t3", "We provided crutches.")],
                    "affirmed", "current", "patient"),
            Finding("f4", "symptom", "left ankle pain",
                    [Evidence("t4", "I have left ankle pain and swelling.")],
                    "affirmed", "current", "patient"),
        ])
        keyed = by_key(build_suggestions(result)[0])
        expected = {
            "auto_accident": "Yes",
            "auto_accident_state": "RI",
            "employment_related": "No",
            "other_accident": "No",
            "referring_provider_role": "DK",
            "procedure_code": "E0114",
            "service_date": "2026-11-15",
            "icd_indicator": "0",
        }
        for key, value in expected.items():
            self.assertEqual(keyed[key].value, value, key)
        self.assertIn(keyed["diagnosis_code"].value, {"S93.401A", "S93.402A"})
        for key in ("patient_phone", "insured_id", "payer_name", "referring_provider_name",
                    "unable_work_from", "hospitalization_from"):
            self.assertNotIn(key, keyed)
        result.fields = apply_edits(result.fields, {
            "procedure_code": "E0114", "diagnosis_code": keyed["diagnosis_code"].value,
            "service_date": "2026-11-15",
        })
        keyed = by_key(build_suggestions(result)[0])
        self.assertEqual(keyed["diagnosis_pointer"].value, "A")
        self.assertEqual(keyed["place_of_service"].value, "20")
        self.assertEqual(keyed["units"].value, "1")
        self.assertEqual(keyed["service_end_date"].value, "2026-11-15")
        self.assertNotIn("emergency", keyed)
        self.assertNotIn("procedure_code_2", keyed)

    def test_same_stated_code_is_not_suggested_on_a_second_line(self):
        result = make_result(
            findings=[finding("f1", "procedure", "crutches"), finding("f2", "diagnosis", "ankle sprain")],
        )
        keyed = by_key(build_suggestions(result)[0])
        self.assertEqual(keyed["procedure_code"].value, "E0114")
        self.assertNotIn("procedure_code_2", keyed)
        dx = keyed["diagnosis_code"].value
        self.assertTrue(dx.startswith("S93.40"))
        self.assertFalse(any(key.startswith("diagnosis_code") and keyed[key].value == dx
                             and key != "diagnosis_code" for key in keyed))


class ApplyingSuggestions(unittest.TestCase):
    def test_deleted_suggestion_and_its_dependents_are_not_offered(self):
        result = make_result(findings=[
            finding("f1", "diagnosis", "immunization"),
            finding("f2", "procedure", "flu shot"),
        ])
        suggestions, _ = build_suggestions(result, {"diagnosis_code"})
        keyed = by_key(suggestions)
        self.assertNotIn("diagnosis_code", keyed)
        self.assertNotIn("diagnosis_pointer", keyed)
        self.assertIn("procedure_code", keyed)

    def test_dependent_suggestion_requires_prior_entries_when_added_individually(self):
        result = make_result(findings=[
            finding("f1", "diagnosis", "immunization"),
            finding("f2", "procedure", "flu shot"),
        ])
        suggestions = by_key(build_suggestions(result)[0])
        self.assertTrue(suggestions["diagnosis_pointer"].requires_pending)
        result.fields = apply_edits(result.fields, {
            "diagnosis_code": suggestions["diagnosis_code"].value,
            "procedure_code": suggestions["procedure_code"].value,
        })
        self.assertFalse(by_key(build_suggestions(result)[0])["diagnosis_pointer"].requires_pending)

    def test_all_suggested_values_pass_manual_edit_validation(self):
        result = make_result(
            turns=[Turn("t1", "Patient", "It was an office visit.")],
            findings=[finding("f1", "symptom", "cough"), finding("f2", "procedure", "flu shot")],
            filled={"diagnosis_code": "J45.909", "illness_date": "2026-11-02",
                    "service_date": "2026-11-02", "tax_id": "12-3456789"})
        suggestions, _ = build_suggestions(result)
        self.assertTrue(suggestions)
        fields = apply_edits(result.fields, {s.field_key: s.value for s in suggestions})
        applied = {f.key: f for f in fields if f.key in {s.field_key for s in suggestions}}
        for item in applied.values():
            self.assertEqual(item.status, "user_entered")


if __name__ == "__main__":
    unittest.main()
