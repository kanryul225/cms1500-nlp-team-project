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

    def test_referring_provider_does_not_blank_patient_name(self):
        self_text = 'My name is Harper Nguyen.'
        referring = 'The ordering provider is Dr. Tomas Rivera.'
        raw = [finding(self_text, 'Harper Nguyen', 'patient_name'),
               Finding('f2', 'patient_name', 'Tomas Rivera',
                       [Evidence('t2', referring, referring.index('Tomas Rivera'),
                                 referring.index('Tomas Rivera') + len('Tomas Rivera'))])]
        with patch.dict(os.environ, {'CLAIM_CONTEXT_BACKEND': 'rules'}), patch(
            'claim_app.pipeline.extract_information', return_value=raw):
            result = run_pipeline('Patient: ' + self_text + '\nDoctor: ' + referring)
        fields = {f.key: f.value for f in result.fields}
        self.assertEqual(fields['patient_name'], 'Harper Nguyen')
        self.assertEqual(fields['referring_provider_name'], 'Dr. Tomas Rivera')

    def test_accident_place_does_not_blank_patient_city(self):
        address = 'For correspondence, use street 27 Wickenden Street, city Providence, state RI.'
        accident = 'This was a car accident in Rhode Island.'
        raw = [finding(address, 'Providence', 'patient_city'),
               finding(address, 'RI', 'patient_state', id_='f2'),
               Finding('f3', 'patient_city', 'Rhode',
                       [Evidence('t2', accident, accident.index('Rhode'), accident.index('Rhode') + 5)]),
               Finding('f4', 'patient_state', 'Island',
                       [Evidence('t2', accident, accident.index('Island'), accident.index('Island') + 6)])]
        with patch.dict(os.environ, {'CLAIM_CONTEXT_BACKEND': 'rules'}), patch(
            'claim_app.pipeline.extract_information', return_value=raw):
            result = run_pipeline('Patient: ' + address + '\nPatient: ' + accident)
        fields = {f.key: f.value for f in result.fields}
        self.assertEqual(fields['patient_city'], 'Providence')
        self.assertEqual(fields['patient_state'], 'RI')

    def test_may_birth_date_is_not_treated_as_uncertain(self):
        text = 'My birth date is May 22, 1952.'
        with patch.dict(os.environ, {'CLAIM_CONTEXT_BACKEND': 'rules'}), patch(
            'claim_app.pipeline.extract_information', return_value=[]):
            result = run_pipeline('Patient: ' + text)
        self.assertEqual(next(f.value for f in result.fields if f.key == 'birth_date'), '1952-05-22')
        self.assertEqual(result.findings[0].assertion, 'affirmed')

    def test_same_name_as_patient_and_insured_still_fills_patient_name(self):
        self_text='My name is Jordan Lee.'
        insured_text='The insured name is Jordan Lee.'
        raw=[finding(self_text,'Jordan Lee','patient_name'),
             Finding('f2','patient_name','Jordan Lee',[Evidence('t2',insured_text,insured_text.index('Jordan Lee'),insured_text.index('Jordan Lee')+len('Jordan Lee'))])]
        with patch.dict(os.environ,{'CLAIM_CONTEXT_BACKEND':'rules'}),patch(
            'claim_app.pipeline.extract_information',return_value=raw):
            result=run_pipeline('Patient: '+self_text+'\nPatient: '+insured_text)
        fields={f.key:f.value for f in result.fields}
        self.assertEqual(fields['patient_name'],'Jordan Lee')
        self.assertEqual(fields['insured_name'],'Jordan Lee')

    def test_insurance_address_does_not_blank_patient_address(self):
        patient='For correspondence, use street 88 Pine Avenue, city Cambridge, postal code 02139.'
        payer='Insurance address is 100 Summer Street. Insurance city is Boston. Insurance zip is 02110.'
        raw=[finding(patient,'88 Pine Avenue','patient_address'),
             finding(patient,'Cambridge','patient_city',id_='f2'),
             finding(patient,'02139','patient_zip',id_='f3'),
             Finding('f4','patient_address','100 Summer Street',[Evidence('t2',payer,payer.index('100 Summer Street'),payer.index('100 Summer Street')+len('100 Summer Street'))]),
             Finding('f5','patient_city','Boston',[Evidence('t2',payer,payer.index('Boston'),payer.index('Boston')+6)]),
             Finding('f6','patient_zip','02110',[Evidence('t2',payer,payer.index('02110'),payer.index('02110')+5)])]
        with patch.dict(os.environ,{'CLAIM_CONTEXT_BACKEND':'rules'}),patch(
            'claim_app.pipeline.extract_information',return_value=raw):
            result=run_pipeline('Patient: '+patient+'\nPatient: '+payer)
        fields={f.key:f.value for f in result.fields}
        self.assertEqual(fields['patient_address'],'88 Pine Avenue')
        self.assertEqual(fields['patient_city'],'Cambridge')
        self.assertEqual(fields['patient_zip'],'02139')
        self.assertEqual(fields['payer_address'],'100 Summer Street')
        self.assertEqual(fields['payer_city'],'Boston')
        self.assertEqual(fields['payer_zip'],'02110')

    def test_labeled_postal_code_not_blocked_by_wide_address(self):
        text='For correspondence, use street 88 Pine Avenue, city Cambridge, state MA, postal code 02139.'
        raw=[finding(text, text[text.index('use street'):],'patient_address')]
        with patch.dict(os.environ,{'CLAIM_CONTEXT_BACKEND':'rules'}),patch(
            'claim_app.pipeline.extract_information',return_value=raw):
            result=run_pipeline('Patient: '+text)
        fields={f.key:f.value for f in result.fields}
        self.assertEqual(fields['patient_zip'],'02139')
        self.assertTrue(fields['patient_address'].startswith('88 Pine Avenue'))
        self.assertNotIn('02139', fields['patient_address'])

    def test_labeled_zip_replaces_fragments(self):
        text='Insurance zip is 02110.'
        start=text.index('02110')
        raw=[finding(text,'02','patient_zip'),
             Finding('f2','patient_zip','1',[Evidence('t1',text,start+2,start+3)])]
        with patch.dict(os.environ,{'CLAIM_CONTEXT_BACKEND':'rules'}),patch(
            'claim_app.pipeline.extract_information',return_value=raw):
            result=run_pipeline('Patient: '+text)
        self.assertEqual(next(f.value for f in result.fields if f.key=='payer_zip'),'02110')
        self.assertEqual(next(f.value for f in result.fields if f.key=='patient_zip'),'')

    def test_labeled_box1_11a_16_17_18_fill_from_source(self):
        text = (
            "Insurance type is Group Health Plan. Insured sex is female. "
            "Insured birth date is March 12, 1985. "
            "I was unable to work from November 28, 2026 to December 5, 2026. "
            "The referring provider is Dr. Priya Raman. Referring provider NPI is 1000001234. "
            "I was hospitalized from November 28, 2026 to December 2, 2026."
        )
        with patch.dict(os.environ, {'CLAIM_CONTEXT_BACKEND': 'rules'}), patch(
            'claim_app.pipeline.extract_information', return_value=[]):
            result = run_pipeline('Patient: ' + text)
        fields = {f.key: f.value for f in result.fields}
        self.assertEqual(fields['insurance_type'], 'Group Health Plan')
        self.assertEqual(fields['insured_sex'], 'F')
        self.assertEqual(fields['insured_birth_date'], '1985-03-12')
        self.assertEqual(fields['unable_work_from'], '2026-11-28')
        self.assertEqual(fields['unable_work_to'], '2026-12-05')
        self.assertEqual(fields['referring_provider_name'], 'Dr. Priya Raman')
        self.assertEqual(fields['referring_provider_npi'], '1000001234')
        self.assertEqual(fields['hospitalization_from'], '2026-11-28')
        self.assertEqual(fields['hospitalization_to'], '2026-12-02')

    def test_insurance_type_not_blocked_by_admin_junk(self):
        text = 'Insurance type is Medicare.'
        start = text.index('Medicare')
        raw = [Finding('f1', 'hospitalization_from', 'Medicare',
                       [Evidence('t1', text, start, start + 8)])]
        with patch.dict(os.environ, {'CLAIM_CONTEXT_BACKEND': 'rules'}), patch(
                'claim_app.pipeline.extract_information', return_value=raw):
            result = run_pipeline('Patient: ' + text)
        self.assertEqual(next(f.value for f in result.fields if f.key == 'insurance_type'), 'Medicare')

    def test_explicit_phone_fills_patient_phone(self):
        text='My phone number is 617-555-0148.'
        with patch.dict(os.environ,{'CLAIM_CONTEXT_BACKEND':'rules'}),patch(
            'claim_app.pipeline.extract_information',return_value=[]):
            result=run_pipeline('Patient: '+text)
        self.assertEqual(next(f.value for f in result.fields if f.key=='patient_phone'),'(617) 555-0148')

    def test_fragmented_ner_phones_are_reassembled(self):
        text = 'My phone number is (401) 555-1234. The insured phone number is 617-555-9876.'
        patient = text.index('(401)')
        insured = text.index('617-555-9876')
        raw = [
            Finding('f1', 'patient_phone', '(401)', [Evidence('t1', text, patient, patient + 5)]),
            Finding('f2', 'insured_phone', '555', [Evidence('t1', text, patient + 7, patient + 10)]),
            Finding('f3', 'patient_phone', '1234', [Evidence('t1', text, patient + 11, patient + 15)]),
            Finding('f4', 'insured_phone', '617', [Evidence('t1', text, insured, insured + 3)]),
            Finding('f5', 'patient_phone', '555', [Evidence('t1', text, insured + 4, insured + 7)]),
            Finding('f6', 'insured_phone', '9876', [Evidence('t1', text, insured + 8, insured + 12)]),
        ]
        with patch.dict(os.environ, {'CLAIM_CONTEXT_BACKEND': 'rules'}), patch(
                'claim_app.pipeline.extract_information', return_value=raw):
            result = run_pipeline('Patient: ' + text)
        fields = {f.key: f.value for f in result.fields}
        self.assertEqual(fields['patient_phone'], '(401) 555-1234')
        self.assertEqual(fields['insured_phone'], '(617) 555-9876')

    def test_admin_junk_does_not_blank_insured_or_hospital_to(self):
        address = 'Insured address is 27 Wickenden Street. Insured city is Providence. Insured state is RI.'
        insurance = 'Insurance state is MD. Insurance city is Baltimore.'
        hospital = 'I was hospitalized from November 15, 2026 to November 16, 2026.'
        visit = 'I received care at urgent care on November 15, 2026.'
        street = address.index('27 Wickenden Street')
        city = address.index('Providence')
        state = address.index('RI')
        md = insurance.index('MD')
        baltimore = insurance.index('Baltimore')
        to_date = hospital.index('November 16, 2026')
        visit_date = visit.index('November 15, 2026')
        raw = [
            Finding('f1', 'insured_address', '27 Wickenden Street',
                    [Evidence('t1', address, street, street + len('27 Wickenden Street'))]),
            Finding('f2', 'insured_address', 'Island', [Evidence('t1', address, 0, 6)]),
            Finding('f3', 'insured_city', 'Providence', [Evidence('t1', address, city, city + 10)]),
            Finding('f4', 'insured_city', 'Rhode', [Evidence('t1', address, 0, 5)]),
            Finding('f5', 'insured_state', 'RI', [Evidence('t1', address, state, state + 2)]),
            Finding('f5b', 'insured_city', 'RI', [Evidence('t1', address, state, state + 2)]),
            Finding('f6', 'insured_state', 'MD', [Evidence('t2', insurance, md, md + 2)]),
            Finding('f7', 'insured_city', 'Baltimore', [Evidence('t2', insurance, baltimore, baltimore + 9)]),
            Finding('f8', 'hospitalization_from', 'November 15, 2026',
                    [Evidence('t3', hospital, hospital.index('November 15, 2026'), hospital.index('November 15, 2026') + 17)]),
            Finding('f9', 'hospitalization_to', 'November 16, 2026',
                    [Evidence('t3', hospital, to_date, to_date + 17)]),
            Finding('f10', 'hospitalization_to', 'November 15, 2026',
                    [Evidence('t4', visit, visit_date, visit_date + 17)]),
        ]
        transcript = 'Patient: ' + address + '\nPatient: ' + insurance + '\nPatient: ' + hospital + '\nPatient: ' + visit
        with patch.dict(os.environ, {'CLAIM_CONTEXT_BACKEND': 'rules'}), patch(
                'claim_app.pipeline.extract_information', return_value=raw):
            result = run_pipeline(transcript)
        fields = {f.key: f.value for f in result.fields}
        self.assertEqual(fields['insured_address'], '27 Wickenden Street')
        self.assertEqual(fields['insured_city'], 'Providence')
        self.assertEqual(fields['insured_state'], 'RI')
        self.assertEqual(fields['payer_state'], 'MD')
        self.assertEqual(fields['payer_city'], 'Baltimore')
        self.assertEqual(fields['hospitalization_from'], '2026-11-15')
        self.assertEqual(fields['hospitalization_to'], '2026-11-16')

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
