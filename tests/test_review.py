"""Distinguish expected exclusions from errors without hiding diagnostics."""
import unittest
from claim_app.review import summarize_review
from claim_app.schema import Field, Finding, Evidence, Issue, PipelineResult, Turn
from claim_app.validation import validate_extraction
from claim_app.mapping import map_to_form

class ReviewTests(unittest.TestCase):
    def test_repeated_errors_group_but_keep_source_and_counts(self):
        fs=[Finding('f1','diagnosis','asthma',[Evidence('t1','I have asthma.')]),Finding('f2','diagnosis','asthma',[Evidence('t2','I do not have asthma.')])]
        issues=[Issue(f.id,'conflict','Conflicting assertions require review.') for f in fs]
        issues += [Issue('f1','subject_mismatch','Excluded.')]
        result=PipelineResult([],fs,[],[],issues,'model')
        rows,counts=summarize_review(result,issues)
        self.assertEqual(len(rows),2)
        self.assertEqual(counts['finding_ids'],2)
        self.assertEqual(counts['excluded_ids'],1)
        self.assertEqual(rows[0]['Findings'],2)
        self.assertIn('I do not have asthma.',rows[0]['Source'])
        self.assertEqual(len(result.issues),3)

    def test_question_is_not_a_conflicting_assertion(self):
        turns=[Turn('t1','doctor','Do you have asthma?'),Turn('t2','patient','I do not have asthma.')]
        fs=[Finding('f1','diagnosis','asthma',[Evidence('t1',turns[0].text)],'uncertain','current','patient'),Finding('f2','diagnosis','asthma',[Evidence('t2',turns[1].text)],'negated','current','patient')]
        self.assertFalse(validate_extraction(turns,fs))

    def test_family_facility_and_insurer_are_not_current_service_facility(self):
        import os
        from unittest.mock import patch
        from claim_app.context import resolve_context
        for text, value, expected in [
            ('My mother receives care at North Valley Hospital.', 'North Valley Hospital', 'family'),
            ('My insurer is Example Health.', 'Example Health', 'insurer'),
        ]:
            start=text.index(value)
            f=Finding('f1','facility_name',value,[Evidence('t1',text,start,start+len(value))])
            with patch.dict(os.environ,{'CLAIM_CONTEXT_BACKEND':'rules'}):
                resolved=resolve_context([Turn('t1','patient',text)],[f])
            self.assertEqual(resolved[0].subject,expected)
            fields,_=map_to_form(resolved,set())
            self.assertEqual(next(f.value for f in fields if f.key=='facility_name'),'')

    def test_old_address_does_not_conflict_with_current_address(self):
        fs=[Finding('f1','patient_address','48 Pine Avenue',[],'affirmed','historical','patient'),Finding('f2','patient_address','12 Oak Street',[],'affirmed','current','patient')]
        fields,issues=map_to_form(fs,set())
        self.assertEqual(next(f.value for f in fields if f.key=='patient_address'),'12 Oak Street')
        self.assertEqual(issues[0].kind,'historical_detail')
