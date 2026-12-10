"""Source joins, tracked spans, reproducibility, and corpus leakage checks."""
import csv
import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from itertools import combinations
from pathlib import Path

from claim_app.ner_data import load_annotations, make_labels
from scripts.build_synthea_ner import BANKS, SPLITS, build_cases, generate, render


class DatasetBuilderTests(unittest.TestCase):
    def test_repeated_values_have_distinct_correct_offsets(self):
        text, spans = render('My father has {d}. I do not have {d}.', {'d':('diabetes','diagnosis')})
        self.assertEqual(len(spans),2)
        self.assertNotEqual(spans[0]['start'],spans[1]['start'])
        self.assertTrue(all(text[e['start']:e['end']]=='diabetes' for e in spans))

    def test_complete_pattern_banks_are_disjoint(self):
        pools=[{p for versions in BANKS.values() for p in versions[i]} for i in range(3)]
        for left,right in combinations(pools,2):
            self.assertFalse(left & right)

    def test_offline_generation_is_reproducible_and_joins_encounters(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            source=root/'source.zip'
            tables={name:[] for name in ['patients','providers','organizations','conditions','procedures','encounters']}
            for index in range(20):
                pid,eid=f'p{index}',f'e{index}'
                tables['patients'].append(dict(Id=pid,FIRST=f'Person{chr(65+index)}',LAST='Sample',BIRTHDATE='1980-01-01',GENDER='F',ADDRESS='10 Test Street',CITY='Test Town',STATE='MA',ZIP='01234'))
                tables['providers'].append(dict(Id=f'd{index}',NPI=str(1000000000+index)))
                tables['organizations'].append(dict(Id=f'o{index}',NAME='Example Clinic'))
                tables['conditions'].append(dict(PATIENT=pid,ENCOUNTER=eid,DESCRIPTION='Asthma (disorder)',CODE='test',SYSTEM='SNOMED'))
                tables['procedures'].append(dict(PATIENT=pid,ENCOUNTER=eid,DESCRIPTION='Blood test (procedure)',CODE='test',SYSTEM='SNOMED'))
                tables['encounters'].append(dict(Id=eid,PATIENT=pid,PROVIDER=f'd{index}',ORGANIZATION=f'o{index}',START='2020-01-01T00:00:00Z'))
                # Same patient, unmatched encounter: must never borrow the
                # first encounter's diagnosis/procedure.
                tables['encounters'].append(dict(Id=eid+'unmatched',PATIENT=pid,PROVIDER=f'd{index}',ORGANIZATION=f'o{index}',START='2020-02-01T00:00:00Z'))
            with zipfile.ZipFile(source,'w') as archive:
                for name,rows in tables.items():
                    stream=io.StringIO()
                    writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
                    writer.writeheader();writer.writerows(rows)
                    archive.writestr('csv/'+name+'.csv',stream.getvalue())
            cases=build_cases(source)
            self.assertEqual(sum(map(len,cases.values())),20)
            for name in ['a','b']:
                generate(source,root/name,seed=42,counts=(26,13,13))
            for split in SPLITS:
                a=(root/'a'/f'ner_{split}.jsonl').read_bytes()
                b=(root/'b'/f'ner_{split}.jsonl').read_bytes()
                self.assertEqual(hashlib.sha256(a).hexdigest(),hashlib.sha256(b).hexdigest())
            with self.assertRaisesRegex(ValueError,'empty output directory'):
                generate(source,root/'a',seed=42,counts=(26,13,13))


class GeneratedCorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=Path('data/synthea_ner')
        cls.manifest=json.loads((cls.root/'manifest.json').read_text())
        cls.ner={s:load_annotations(str(cls.root/f'ner_{s}.jsonl')) for s in SPLITS}
        cls.dialogues={s:[json.loads(line) for line in (cls.root/f'conversations_{s}.jsonl').read_text().splitlines()] for s in SPLITS}

    def test_requested_counts_and_all_categories_are_present(self):
        for split,count in zip(SPLITS,[1000,200,200]):
            self.assertEqual(len(self.dialogues[split]),count)
            self.assertEqual(len(self.ner[split]),self.manifest['splits'][split]['annotated_utterances'])
            self.assertEqual(len({e['category'] for r in self.ner[split] for e in r['entities']}),13)
            self.assertTrue(any(not r['entities'] for r in self.ner[split]))
        for split in SPLITS[1:]:
            self.assertTrue(set(make_labels(self.ner[split]))<=set(make_labels(self.ner['train'])))

    def test_patient_pattern_and_text_separation(self):
        for left,right in combinations(SPLITS,2):
            self.assertFalse(set(self.manifest['patient_splits'][left]) & set(self.manifest['patient_splits'][right]))
            self.assertFalse({r['text'] for r in self.ner[left]} & {r['text'] for r in self.ner[right]})
            self.assertFalse({t['template_id'] for d in self.dialogues[left] for t in d['turns']} & {t['template_id'] for d in self.dialogues[right] for t in d['turns']})

    def test_provenance_and_training_record_links(self):
        for split in SPLITS:
            records={r['id']:r for r in self.ner[split]}
            ids=set(self.manifest['patient_splits'][split])
            for dialogue in self.dialogues[split]:
                self.assertIn(dialogue['patient_id'],ids)
                for turn in dialogue['turns']:
                    self.assertIn(turn['fact_origin'],{'synthea_derived','scripted_augmentation'})
                    self.assertEqual(turn['text'],records[turn['ner_record_id']]['text'])
                    self.assertEqual(turn['entities'],records[turn['ner_record_id']]['entities'])
                    for entity in turn['entities']:
                        self.assertTrue(turn['text'][entity['start']:entity['end']].strip())


if __name__=='__main__':
    unittest.main()
