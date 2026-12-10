"""Error reporting must agree with multiset mention scoring."""
import unittest
from dataclasses import replace
from claim_app.schema import Finding, Evidence
from scripts.evaluate_ner import mismatch_items
from evaluation.metrics import evaluate_extraction


class EvaluationReportTests(unittest.TestCase):
    def test_wrong_and_missing_items_and_duplicate_predictions(self):
        expected=Finding('gold','symptom','cough',[Evidence('t1','I have a cough.')])
        duplicate=replace(expected,id='copy')
        wrong=Finding('wrong','diagnosis','flu',[Evidence('t1','I have a cough.')])
        predicted=[expected,duplicate,wrong]
        extra,missing=mismatch_items(predicted,[expected])
        self.assertEqual([f.id for f in extra],['copy','wrong'])
        self.assertFalse(missing)
        score=evaluate_extraction(predicted,[expected])
        self.assertEqual(len(extra),score['false_positives'])
        self.assertEqual(len(missing),score['false_negatives'])

    def test_case_whitespace_and_ids_follow_shared_metric(self):
        expected=Finding('gold','symptom','chest pain',[Evidence('t1','text')])
        predicted=replace(expected,id='other',value='CHEST  PAIN')
        self.assertEqual(mismatch_items([predicted],[expected]),([],[]))
        self.assertEqual(mismatch_items([],[expected]),([],[expected]))


if __name__=='__main__':
    unittest.main()
