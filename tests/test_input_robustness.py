"""Regression cases for ordinary expressions and conservative failure handling."""
import os
import unittest
from unittest.mock import patch
from claim_app.dates import normalize_date
from claim_app.editor import apply_edits, draft_issues
from claim_app.form_values import normalize_value
from claim_app.mapping import map_to_form
from claim_app.pipeline import run_pipeline
from claim_app.preprocess import preprocess_transcript
from claim_app.schema import Evidence, Field, Finding, Turn
from claim_app.span_repair import repair_source_spans
from claim_app.context import resolve_context


def finding(text, value, category='birth_date', id_='f1'):
    start = text.index(value)
    return Finding(id_, category, value, [Evidence('t1', text, start, start+len(value))])


class InputRobustnessTests(unittest.TestCase):
    def test_complete_dates(self):
        for value in ['1990-08-24', '08/24/1990', 'August 24, 1990', 'Aug. 24, 1990',
                      'August 24th, 1990', '24 August 1990', '24th Aug 1990']:
            with self.subTest(value=value):
                self.assertEqual(normalize_date(value), '1990-08-24')
        self.assertEqual(normalize_date('February 29, 2000'), '2000-02-29')

    def test_never_invent_date_components(self):
        for value in ['August 24', '1990', '08/24/90', 'next week', 'yesterday',
                      'February 29, 1900', 'February 30, 2000', '24/08/1990', '0001-01-01']:
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize_date(value)

    def test_split_date_recovers_one_grounded_entity_and_maps(self):
        text = 'My birth date is August 24, 1990. I am male.'
        raw = [finding(text,'August 24'), finding(text,'1990',id_='f2')]
        with patch.dict(os.environ, {'CLAIM_CONTEXT_BACKEND':'rules'}), patch('claim_app.pipeline.extract_information',return_value=raw):
            result=run_pipeline('Patient: '+text)
        self.assertEqual(len(result.findings),1)
        self.assertEqual(result.findings[0].value,'August 24, 1990')
        self.assertEqual(next(f.value for f in result.fields if f.key=='birth_date'),'1990-08-24')
        self.assertFalse(result.issues)

    def test_explicit_date_can_be_missed_but_never_unlabelled_date(self):
        turns=[Turn('t1','patient','My DOB is August 24, 1990.')]
        repaired=repair_source_spans(turns,[])
        self.assertEqual(repaired[0].value,'August 24, 1990')
        self.assertEqual(repair_source_spans([Turn('t1','patient','August 24, 1990.')],[]),[])

    def test_family_birthdate_and_questions_stay_out_of_patient_box(self):
        for text in ["My mother was born on August 24, 1990.", 'Is your birth date August 24, 1990?']:
            with patch.dict(os.environ,{'CLAIM_CONTEXT_BACKEND':'rules'}),patch('claim_app.pipeline.extract_information',return_value=[]):
                result=run_pipeline('Doctor: '+text)
            self.assertEqual(next(f.value for f in result.fields if f.key=='birth_date'),'')

    def test_two_dates_are_not_merged_or_silently_selected(self):
        text='My birth date is August 24, 1990. My birth date is August 25, 1990.'
        with patch.dict(os.environ,{'CLAIM_CONTEXT_BACKEND':'rules'}),patch('claim_app.pipeline.extract_information',return_value=[]):
            result=run_pipeline('Patient: '+text)
        self.assertEqual(len(result.findings),2)
        self.assertEqual(next(f.value for f in result.fields if f.key=='birth_date'),'')
        self.assertTrue(any(i.kind=='conflict' for i in result.issues))

    def test_lists_do_not_drop_negation(self):
        text='I have no fever, cough or chest pain.'
        with patch.dict(os.environ,{'CLAIM_CONTEXT_BACKEND':'rules'}):
            resolved=resolve_context([Turn('t1','patient',text)], [finding(text,'fever','symptom'),finding(text,'cough','symptom',id_='f2')])
        self.assertEqual([f.assertion for f in resolved],['negated','negated'])

    def test_curly_apostrophe_and_not_only(self):
        for text, expected in [("I don’t have a cough.",'negated'),('I have not only a cough but also fatigue.','affirmed'),('We cannot rule out a cough.','uncertain')]:
            with patch.dict(os.environ,{'CLAIM_CONTEXT_BACKEND':'rules'}):
                result=resolve_context([Turn('t1','patient',text)], [finding(text,'cough','symptom')])
            self.assertEqual(result[0].assertion,expected)

    def test_address_labels_are_trimmed_with_exact_offsets(self):
        text='For correspondence, use street 12 Oak Street, city Boston.'
        repaired=repair_source_spans([Turn('t1','patient',text)], [finding(text,'use street 12 Oak Street','patient_address'),finding(text,'city Boston','patient_city',id_='f2')])
        self.assertEqual([f.value for f in repaired],['12 Oak Street','Boston'])
        for f in repaired:
            e=f.evidence[0]
            self.assertEqual(text[e.start:e.end],f.value)

    def test_money_state_zip_and_phone_formats(self):
        self.assertEqual(normalize_value('$1,250.50','money'),'1250.50')
        self.assertEqual(normalize_value('Massachusetts','state'),'MA')
        self.assertEqual(normalize_value('02114','zip'),'02114')
        self.assertEqual(normalize_value('+1 (617) 555-0123','phone'),'(617) 555-0123')
        for value,kind in [('1,25.50','money'),('NaN','money'),('1e3','money'),('2114','zip'),('123','phone'),('Atlantis','state')]:
            with self.subTest(value=value),self.assertRaises(ValueError):normalize_value(value,kind)

    def test_edits_are_atomic_and_do_not_preserve_bad_values(self):
        fields=[Field('patient_name','2','Name','Alex'),Field('birth_date','3','DOB','')]
        with self.assertRaises(ValueError):apply_edits(fields,{'patient_name':'Sam','birth_date':'February 30, 1990'})
        self.assertEqual(fields[0].value,'Alex')
        edited=apply_edits(fields,{'birth_date':'August 24, 1990'})
        self.assertEqual(edited[1].value,'1990-08-24')
        self.assertEqual(edited[1].status,'user_entered')

    def test_cross_field_edits_require_review(self):
        fields=[Field('service_date','24A','From','2026-12-08'),Field('service_end_date','24A','To','2026-12-07'),Field('diagnosis_pointer','24E','Pointer','B')]
        self.assertEqual({i.kind for i in draft_issues(fields)},{'date_order','unresolved_pointer'})

    def test_family_birthday_does_not_block_the_patient_birthday(self):
        text='My mother was born on August 24, 1960. I was born on August 24, 1990.'
        with patch.dict(os.environ,{'CLAIM_CONTEXT_BACKEND':'rules'}),patch('claim_app.pipeline.extract_information',return_value=[]):
            result=run_pipeline('Patient: '+text)
        self.assertEqual(next(f.value for f in result.fields if f.key=='birth_date'),'1990-08-24')

    def test_offsets_cannot_borrow_context_outside_the_quote(self):
        from claim_app.validation import validate_extraction
        text='Alex is the patient. Alex is the insured.'
        item=Finding('f1','patient_name','Alex',[Evidence('t1','Alex is the patient.',21,25)],'affirmed','current','patient')
        self.assertTrue(any(i.kind=='unsupported' for i in validate_extraction([Turn('t1','patient',text)],[item])))

    def test_empty_speaker_lines_and_aliases(self):
        turns=preprocess_transcript('Doctor:\nPatient: Hello.\n의사: Hi.\n환자: Yes.')
        self.assertEqual([t.speaker for t in turns],['patient','doctor','patient'])

if __name__=='__main__':unittest.main()
