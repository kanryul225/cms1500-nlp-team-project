"""Verify new supervision and integration boundaries without real training."""
import json
import os
from itertools import combinations
from pathlib import Path
import unittest
from unittest.mock import patch

from claim_app.ner_data import load_annotations,make_labels
from claim_app.context import resolve_context
from claim_app.mapping import map_to_form
from claim_app.schema import Evidence,Finding,Turn

ROOT=Path('data/robust_ner_v2')

class RobustCorpusTests(unittest.TestCase):
    def test_split_and_vocabulary_integrity(self):
        rows={split:load_annotations(str(ROOT/f'ner_{split}.jsonl')) for split in ('train','validation','test')}
        for a,b in combinations(rows,2):
            self.assertFalse({r['id'] for r in rows[a]} & {r['id'] for r in rows[b]})
            self.assertFalse({r['text'] for r in rows[a]} & {r['text'] for r in rows[b]})
        old=load_annotations('data/synthea_ner/ner_train.jsonl')
        self.assertEqual(make_labels(old),make_labels(rows['train']))
        self.assertTrue(any(not r['entities'] and '555' in r['text'] for r in rows['train']))
        self.assertTrue(any(any(r['text'][e['start']:e['end']].startswith('New York') for e in r['entities'] if e['category']=='patient_state') for r in rows['train']))
        self.assertTrue(any(any('Apt' in r['text'][e['start']:e['end']] for e in r['entities'] if e['category']=='patient_address') for r in rows['train']))

class PersonIntegrationTests(unittest.TestCase):
    def test_named_insured_does_not_replace_patient(self):
        texts=['My name is Maria Bennett.','My husband is Daniel Bennett.','Daniel Bennett is the insured person, and I am his spouse.']
        turns=[Turn(f't{i}','patient',text) for i,text in enumerate(texts)]
        fs=[]
        for i,name in enumerate(['Maria Bennett','Daniel Bennett','Daniel Bennett']):
            start=texts[i].index(name);fs.append(Finding(f'f{i}','patient_name',name,[Evidence(f't{i}',texts[i],start,start+len(name))]))
        with patch.dict(os.environ,{'CLAIM_CONTEXT_BACKEND':'rules'}):resolved=resolve_context(turns,fs)
        fields,_=map_to_form(resolved,set())
        self.assertEqual(next(f.value for f in fields if f.key=='patient_name'),'Maria Bennett')
        self.assertEqual(resolved[2].subject,'insured')

    def test_his_birthday_keeps_relative_role(self):
        turns=[Turn('t0','patient','My husband is Daniel Bennett. His birthday is June 18, 1985.')]
        text=turns[0].text;fs=[]
        for i,(value,category) in enumerate([('Daniel Bennett','patient_name'),('June 18, 1985','birth_date')]):
            start=text.index(value);fs.append(Finding(f'f{i}',category,value,[Evidence('t0',text,start,start+len(value))]))
        with patch.dict(os.environ,{'CLAIM_CONTEXT_BACKEND':'rules'}):resolved=resolve_context(turns,fs)
        self.assertEqual(resolved[1].subject,'family')

    def test_rejected_date_does_not_block_corrected_date(self):
        texts=['Someone wrote November 16, 1987. That is wrong.','My correct date of birth is November 6, 1987.']
        turns=[Turn(f't{i}','patient',text) for i,text in enumerate(texts)]
        fs=[]
        for i,value in enumerate(['November 16, 1987','November 6, 1987']):
            start=texts[i].index(value);fs.append(Finding(f'f{i}','birth_date',value,[Evidence(f't{i}',texts[i],start,start+len(value))]))
        with patch.dict(os.environ,{'CLAIM_CONTEXT_BACKEND':'rules'}):resolved=resolve_context(turns,fs)
        fields,_=map_to_form(resolved,set())
        self.assertEqual(next(f.value for f in fields if f.key=='birth_date'),'1987-11-06')

    def test_invalid_zip_candidate_cannot_poison_a_valid_zip(self):
        fs=[Finding('bad','patient_zip','617',[],'affirmed','current','patient'),Finding('good','patient_zip','02114',[],'affirmed','current','patient')]
        fields,issues=map_to_form(fs,set())
        self.assertEqual(next(f.value for f in fields if f.key=='patient_zip'),'02114')
        self.assertEqual(issues[0].target,'bad')
