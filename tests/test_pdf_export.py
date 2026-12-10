"""Exercise real template rendering and export boundaries."""
import unittest
import pymupdf
from claim_app.form_fields import FIELD_DEFINITIONS
from claim_app.pdf_export import BOXES, CHECKS, export_pdf, render_preview
from claim_app.schema import Field

class PDFExportTests(unittest.TestCase):
    def test_registry_is_renderable(self):
        self.assertEqual({d.key for d in FIELD_DEFINITIONS}, set(BOXES) | set(CHECKS))

    def test_current_values_and_blanks(self):
        fields = [Field('patient_name', '2', 'Patient name', 'Alex Sample'),
                  Field('insured_name', '4', 'Insured name', ''),
                  Field('procedure_code_6', '24D', 'Procedure', '99213'),
                  Field('birth_date', '3', 'Birth date', '1990-08-24')]
        before = export_pdf(fields)
        with pymupdf.open(stream=before, filetype='pdf') as document:
            self.assertEqual(len(document), 1)
            text = ' '.join(document[0].get_text().split())
            self.assertIn('Alex Sample', text)
            self.assertIn('99213', text)
            self.assertIn('08 24 1990', text)
            self.assertLess(document[0].search_for('Alex Sample')[0].y0, 180)
        fields[0].value = 'Edited Name'
        with pymupdf.open(stream=export_pdf(fields), filetype='pdf') as document:
            self.assertIn('Edited Name', document[0].get_text())
            self.assertNotIn('Alex Sample', document[0].get_text())
        self.assertTrue(render_preview(before).startswith(b'\x89PNG'))

    def test_date_formats_share_validation_and_ambiguous_year_is_rejected(self):
        with pymupdf.open(stream=export_pdf([Field('birth_date','3','DOB','August 24, 1990')]),filetype='pdf') as doc:
            self.assertIn('08 24 1990',' '.join(doc[0].get_text().split()))
        with self.assertRaises(ValueError):
            export_pdf([Field('birth_date','3','DOB','08/24/90')])

    def test_cross_field_and_duplicate_errors_block_export(self):
        for fields in [
            [Field('service_date','24A','From','2026-12-08'),Field('service_end_date','24A','To','2026-12-07')],
            [Field('diagnosis_pointer','24E','Pointer','B')],
            [Field('patient_name','2','Name','Alex'),Field('patient_name','2','Name','Sam')],
        ]:
            with self.assertRaises(ValueError):export_pdf(fields)

    def test_invalid_entries_do_not_silently_disappear(self):
        for key, value in [('patient_name', 'x' * 1000), ('sex', 'invalid'),
                           ('birth_date', 'not a date')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                export_pdf([Field(key, '', '', value)])

if __name__ == '__main__':
    unittest.main()
