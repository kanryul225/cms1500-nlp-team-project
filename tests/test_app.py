"""Streamlit interaction tests use controlled pipeline results, not model scores."""
from copy import deepcopy
from pathlib import Path
import os
import unittest
from unittest.mock import patch
import pymupdf
from streamlit.testing.v1 import AppTest
from claim_app.demos import DEMOS
from claim_app.mapping import map_to_form
from claim_app.pdf_export import export_pdf
from claim_app.schema import Evidence, Finding, PipelineResult, Turn, Issue
from claim_app.suggestions import build_suggestions


class AppInteractionTests(unittest.TestCase):
    def setUp(self):
        self.env=patch.dict(os.environ,dict(os.environ));self.env.start();self.addCleanup(self.env.stop)
        fact=Finding('f1','patient_name','Alex Sample',[Evidence('t1','My name is Alex Sample.',11,22)],'affirmed','current','patient')
        fields,_=map_to_form([fact],set())
        dob=next(f for f in fields if f.key=='birth_date');dob.status='review_required'
        fixture=PipelineResult([Turn('t1','patient','My name is Alex Sample.')],[fact],[],fields,[Issue('birth_date','invalid_format','Old date issue')],'model')
        self.pipeline=patch('claim_app.pipeline.run_pipeline',side_effect=lambda text:deepcopy(fixture))
        self.pipeline.start();self.addCleanup(self.pipeline.stop)
        self.app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py'),default_timeout=30).run()

    def click(self,label):
        next(b for b in self.app.button if b.label==label).click().run()
        self.assertFalse(self.app.exception)

    def create(self):
        self.app.radio[0].set_value(DEMOS[0]['title']).run()
        self.click('Fill in my form')

    def test_generate_is_available_before_textarea_blur(self):
        button=next(b for b in self.app.button if b.label=='Fill in my form')
        self.assertFalse(button.disabled)
        # Stage text and click in the same run, without a separate blur/rerun.
        text='Patient: My name is Alex Sample.'
        self.app.text_area[0].set_value(text)
        with patch('claim_app.pipeline.run_pipeline',return_value=deepcopy(self.app_fixture())) as run:
            self.click('Fill in my form')
            run.assert_called_once_with(text)
        self.assertEqual(self.app.session_state['input_snapshot'],text)

    def app_fixture(self):
        fact=Finding('f1','patient_name','Alex Sample',[Evidence('t1','My name is Alex Sample.')],'affirmed','current','patient')
        fields,_=map_to_form([fact],set())
        return PipelineResult([Turn('t1','patient','My name is Alex Sample.')],[fact],[],fields,[],'model')

    def test_empty_generate_shows_guidance_without_calling_model(self):
        with patch('claim_app.pipeline.run_pipeline') as run:
            self.click('Fill in my form')
            run.assert_not_called()
        self.assertTrue(any('Enter a conversation' in warning.value for warning in self.app.warning))
        self.assertNotIn('result',self.app.session_state)

    def test_selecting_a_demo_pastes_the_example(self):
        self.assertFalse(any(b.label == 'Try an example' for b in self.app.button))
        self.app.radio[0].set_value(DEMOS[1]['title']).run()
        self.assertEqual(self.app.text_area[0].value, DEMOS[1]['text'])
        self.assertIn('88 Pine Avenue', self.app.text_area[0].value)
        self.assertIn('Insured address is 88 Pine Avenue', self.app.text_area[0].value)
        self.app.radio[0].set_value(DEMOS[2]['title']).run()
        self.assertEqual(self.app.text_area[0].value, DEMOS[2]['text'])
        self.assertIn('unable to work from November 28, 2026', self.app.text_area[0].value)
        self.app.radio[0].set_value(DEMOS[3]['title']).run()
        self.assertEqual(self.app.text_area[0].value, DEMOS[3]['text'])
        self.assertIn('car accident in Rhode Island', self.app.text_area[0].value)
        self.assertIn('North Valley Urgent Care', self.app.text_area[0].value)
        self.app.radio[0].set_value(DEMOS[0]['title']).run()
        self.assertEqual(self.app.text_area[0].value, DEMOS[0]['text'])

    def test_edit_normalization_warning_refresh_and_persistence(self):
        self.create()
        next(t for t in self.app.text_input if t.label=='Date of birth').set_value('August 24, 1990')
        self.click('Save changes')
        result=self.app.session_state['result']
        self.assertEqual(next(f.value for f in result.fields if f.key=='birth_date'),'1990-08-24')
        self.assertFalse(result.issues)
        self.assertFalse(any('Old date issue' in w.value for w in self.app.warning))
        with pymupdf.open(stream=export_pdf(result.fields),filetype='pdf') as doc:
            self.assertIn('08 24 1990',' '.join(doc[0].get_text().split()))
        self.click('Diagnoses')
        self.click('Patient information')
        self.assertEqual(next(t.value for t in self.app.text_input if t.label=='Date of birth'),'1990-08-24')

    def test_conversation_stays_open_after_generation_and_saving(self):
        self.create()
        transcript=self.app.text_area[0].value
        self.assertEqual(transcript,self.app.session_state['input_snapshot'])
        self.assertFalse(any('transcript' in item.label.lower() for item in self.app.expander))
        self.click('Save changes')
        self.assertEqual(self.app.text_area[0].value,transcript)
        self.assertFalse(any('transcript' in item.label.lower() for item in self.app.expander))

    def test_invalid_manual_entry_is_rejected_atomically(self):
        self.create()
        next(t for t in self.app.text_input if t.label=='Full name').set_value('Changed Name')
        next(t for t in self.app.text_input if t.label=='Date of birth').set_value('February 30, 1990')
        self.click('Save changes')
        self.assertTrue(any('not saved' in e.value for e in self.app.error))
        self.assertEqual(next(f.value for f in self.app.session_state['result'].fields if f.key=='patient_name'),'Alex Sample')

    def test_clean_workspace_keeps_every_field_accessible(self):
        self.assertFalse(self.app.sidebar.children)
        self.assertFalse(self.app.get('metric'))
        self.create()
        sections=[b.label for b in self.app.button if b.key and b.key.startswith('claim_nav_')]
        field_count=0
        for section in sections:
            self.click(section)
            self.assertFalse(self.app.exception)
            field_count+=len(self.app.text_input)+len(self.app.selectbox)
        self.assertEqual(field_count,205)

    def test_section_counts_refresh_after_fill_and_clear(self):
        self.create()
        self.assertIn('data-section="Patient information" data-filled="1" data-total="8"', '\n'.join(m.value for m in self.app.markdown))
        markup='\n'.join(m.value for m in self.app.markdown)
        self.assertIn('data-field="patient_phone"', markup)
        next(t for t in self.app.text_input if t.label=='Phone number').set_value('617-555-0123')
        self.click('Save changes')
        self.assertIn('data-section="Patient information" data-filled="2" data-total="8"', '\n'.join(m.value for m in self.app.markdown))
        markup='\n'.join(m.value for m in self.app.markdown)
        self.assertNotIn('data-field="patient_phone"',markup)
        next(t for t in self.app.text_input if t.label=='Phone number').set_value('  ')
        self.click('Save changes')
        self.assertIn('data-section="Patient information" data-filled="1" data-total="8"', '\n'.join(m.value for m in self.app.markdown))
        self.click('Insurance details')
        next(t for t in self.app.selectbox if t.label=='Patient relationship to insured').select('Self')
        self.click('Save changes')
        self.assertEqual(self.app.session_state['claim_section'],'Insurance details')
        self.assertIn('data-section="Insurance details" data-filled="1"', '\n'.join(m.value for m in self.app.markdown))

    def test_dropdown_selection_survives_save_and_can_be_cleared(self):
        self.create()
        sex = next(t for t in self.app.selectbox if t.label == 'Sex')
        self.assertIsNone(sex.value)
        self.assertEqual(sex.options, ['Leave blank', 'Male', 'Female'])
        sex.select('M')
        self.click('Save changes')
        sex = next(t for t in self.app.selectbox if t.label == 'Sex')
        self.assertEqual(sex.value, 'M')
        self.assertEqual(sex.options, ['Leave blank', 'Male', 'Female'])
        self.click('Diagnoses')
        self.click('Patient information')
        self.assertEqual(next(t.value for t in self.app.selectbox if t.label == 'Sex'), 'M')
        next(t for t in self.app.selectbox if t.label == 'Sex').select('')
        self.click('Save changes')
        self.assertEqual(next(f.value for f in self.app.session_state['result'].fields if f.key == 'sex'), '')
        self.assertIsNone(next(t.value for t in self.app.selectbox if t.label == 'Sex'))

    def test_every_dropdown_option_can_be_saved_without_duplicates(self):
        self.create()
        sections = [b.label for b in self.app.button if b.key and b.key.startswith('claim_nav_')]
        checked = set()
        for section in sections:
            self.click(section)
            for label in [widget.label for widget in self.app.selectbox]:
                widget = next(w for w in self.app.selectbox if w.label == label)
                self.assertEqual(len(widget.options), len(set(widget.options)))
                for option in list(widget.options)[1:]:
                    widget = next(w for w in self.app.selectbox if w.label == label)
                    # select_index exercises the displayed choices, including acronyms.
                    widget.select_index(widget.options.index(option))
                    self.click('Save changes')
                    self.assertFalse(self.app.error, (section, label, option))
                    saved = next(w for w in self.app.selectbox if w.label == label)
                    self.assertEqual(saved.options, widget.options)
                    self.assertEqual(saved.format_func(saved.value), option)
                checked.add((section, label))
        self.assertEqual(len(checked), 11)

    def test_add_all_suggestions_applies_confirmed_entries(self):
        fact=Finding('f1','patient_name','Alex Sample',[Evidence('t1','My name is Alex Sample.',11,22)],'affirmed','current','patient')
        fields,_=map_to_form([fact],set())
        fixture=PipelineResult(
            [Turn('t1','Patient','I am the insured. This is not work related.')],
            [fact],[],fields,[],'model')
        self.app.radio[0].set_value(DEMOS[0]['title']).run()
        with patch('claim_app.pipeline.run_pipeline',return_value=deepcopy(fixture)):
            self.click('Fill in my form')
        self.assertEqual(next(f.value for f in self.app.session_state['result'].fields if f.key=='insured_name'),'')
        next(b for b in self.app.button if b.label=='Add all suggestions').click().run()
        self.assertFalse(self.app.exception)
        result=self.app.session_state['result']
        self.assertEqual(next(f.value for f in result.fields if f.key=='insured_name'),'Alex Sample')
        self.assertEqual(next(f.status for f in result.fields if f.key=='insured_name'),'user_entered')
        self.assertEqual(next(f.value for f in result.fields if f.key=='employment_related'),'No')

    def test_add_all_includes_reviewed_dependent_suggestions(self):
        findings = [
            Finding('f1', 'diagnosis', 'immunization', [Evidence('t1', 'immunization')],
                    'affirmed', 'current', 'patient'),
            Finding('f2', 'procedure', 'flu shot', [Evidence('t1', 'flu shot')],
                    'affirmed', 'current', 'patient'),
        ]
        fields, _ = map_to_form([], set())
        fixture = PipelineResult([Turn('t1', 'Patient', 'It was an office visit.')],
                                 findings, [], fields, [], 'model')
        self.app.radio[0].set_value(DEMOS[0]['title']).run()
        with patch.dict(os.environ, {'CLAIM_CONTEXT_BACKEND': 'rules'}):
            with patch('claim_app.pipeline.run_pipeline', return_value=deepcopy(fixture)):
                self.click('Fill in my form')
            pointer = next(b for b in self.app.button if b.key and b.key.endswith('_diagnosis_pointer'))
            self.assertTrue(pointer.disabled)
            self.click('Add all suggestions')
        values = {f.key: f.value for f in self.app.session_state['result'].fields}
        self.assertEqual(values['diagnosis_code'], 'Z23')
        self.assertEqual(values['procedure_code'], 'G0008')
        self.assertEqual(values['diagnosis_pointer'], 'A')
        self.assertEqual(values['units'], '1')
        self.assertEqual(values['place_of_service'], '11')
        self.assertFalse(build_suggestions(self.app.session_state['result'])[0])

    def test_delete_suggestion_excludes_it_from_add_all(self):
        fact = Finding('f1', 'patient_name', 'Alex Sample', [Evidence('t1', 'My name is Alex Sample.')],
                       'affirmed', 'current', 'patient')
        fields, _ = map_to_form([fact], set())
        fixture = PipelineResult(
            [Turn('t1', 'Patient', 'I am the insured. This is not work related.')],
            [fact], [], fields, [], 'model')
        self.app.radio[0].set_value(DEMOS[0]['title']).run()
        with patch.dict(os.environ, {'CLAIM_CONTEXT_BACKEND': 'rules'}):
            with patch('claim_app.pipeline.run_pipeline', return_value=deepcopy(fixture)):
                self.click('Fill in my form')
            next(b for b in self.app.button if b.key and b.key.endswith('sug_delete_1_employment_related')).click().run()
            self.assertFalse(self.app.exception)
            self.assertIn('employment_related', self.app.session_state['rejected_suggestions'])
            with patch('claim_app.pipeline.run_pipeline', return_value=deepcopy(fixture)):
                self.click('Fill in my form')
            self.assertEqual(self.app.session_state['rejected_suggestions'], set())
            next(b for b in self.app.button if b.key and b.key.endswith('sug_delete_2_employment_related')).click().run()
            self.click('Add all suggestions')
            result = self.app.session_state['result']
            self.assertEqual(next(f.value for f in result.fields if f.key == 'employment_related'), '')
            self.assertEqual(next(f.value for f in result.fields if f.key == 'insured_name'), 'Alex Sample')
            self.assertNotIn('employment_related', {
                s.field_key for s in build_suggestions(result, self.app.session_state['rejected_suggestions'])[0]
            })

    def test_changed_text_and_failed_run_hide_old_downloads(self):
        self.create()
        self.app.text_area[0].set_value('Patient: New transcript.').run()
        self.assertFalse(self.app.get('download_button'))
        with patch('claim_app.pipeline.run_pipeline',side_effect=ValueError('Controlled failure')):
            self.click('Fill in my form')
        self.assertNotIn('result',self.app.session_state)
        self.assertFalse(self.app.get('download_button'))
