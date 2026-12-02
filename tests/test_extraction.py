"""Member A: BIO, grounding, data, and optional real local BERT smoke tests."""
import importlib.util
import json
import os
import tempfile
import unittest
from argparse import Namespace
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from claim_app.extraction import BertNER, ExtractionConfig, ExtractionError, check_labels, decode_bio, extract_information
from claim_app.ner_data import load_annotations, make_labels, prepare_features
from claim_app.schema import Evidence, Finding, Turn
from evaluation.extraction_metrics import evaluate_extraction


class ExtractionTests(unittest.TestCase):
    def test_bio_subwords_preserve_original_text_and_case(self):
        text = 'A headache today.'
        spans = decode_bio(text, [(0,1,'O'), (2,6,'B-symptom'), (6,10,'I-symptom'), (11,16,'O')])
        self.assertEqual(spans, [(2,10,'symptom')])
        self.assertEqual(text[spans[0][0]:spans[0][1]], 'headache')

    def test_multiword_entities_and_orphan_i_repair(self):
        spans = decode_bio('Alex Example cough', [(0,4,'I-patient_name'),(5,12,'I-patient_name'),(13,18,'I-symptom')])
        self.assertEqual(spans, [(0,12,'patient_name'),(13,18,'symptom')])

    def test_repeated_mentions_are_separate_and_context_stays_with_b(self):
        text='My mother has asthma. I do not have asthma.'
        backend=Mock()
        first, second=text.index('asthma'), text.rindex('asthma')
        backend.predict.return_value=[(first,first+6,'B-diagnosis'),(second,second+6,'B-diagnosis')]
        result=extract_information([Turn('t1','patient',text)],backend=backend)
        self.assertEqual([f.value for f in result],['asthma','asthma'])
        self.assertEqual([f.id for f in result],['f1','f2'])
        for f in result:
            ev = f.evidence[0]
            self.assertEqual(ev.quote, text)
            self.assertEqual(text[ev.start:ev.end], f.value)
            self.assertIsNone(f.assertion)
            self.assertIsNone(f.timing)
            self.assertIsNone(f.subject)
            self.assertIsNone(f.service_line)
            self.assertIsNone(f.diagnosis_slot)

    def test_invalid_offsets_and_manual_categories_are_rejected(self):
        for predictions in [[(-1,2,'B-symptom')],[(0,99,'B-symptom')],[(0,3,'B-symptom'),(2,4,'I-symptom')],
                            [(0,1,'B-patient_signature')],[(0,1,'LABEL_0')]]:
            with self.subTest(predictions=predictions):
                with self.assertRaises(ExtractionError):
                    decode_bio('test',predictions)

    def test_nonwhitespace_gaps_are_not_silently_included(self):
        spans=decode_bio('cough but fever',[(0,5,'B-symptom'),(10,15,'I-symptom')])
        self.assertEqual(spans,[(0,5,'symptom'),(10,15,'symptom')])

    def test_empty_extraction_is_valid_and_no_model_call_on_bad_input(self):
        backend=Mock()
        backend.predict.return_value=[(0,5,'O')]
        self.assertEqual(extract_information([Turn('t1','patient','hello')],backend=backend),[])
        backend.reset_mock()
        for turns in [[],[Turn('t1','patient','')],[Turn('t1','patient','x'),Turn('t1','patient','y')]]:
            with self.assertRaises(ExtractionError):
                extract_information(turns,backend=backend)
        backend.predict.assert_not_called()

    def test_model_failure_is_explicit_and_no_partial_output(self):
        backend=Mock()
        backend.predict.side_effect=[[(0,5,'B-symptom')],RuntimeError('internal error')]
        with self.assertRaises(ExtractionError):
            extract_information([Turn('t1','patient','cough'),Turn('t2','patient','fever')],backend=backend)

    def test_checkpoint_and_label_contract(self):
        self.assertEqual(check_labels({0:'O',1:'B-symptom',2:'I-symptom'}),['O','B-symptom','I-symptom'])
        for labels in [{0:'LABEL_0',1:'LABEL_1'}, {0:'O',1:'B-PER',2:'I-PER'},
                       {0:'O',1:'B-symptom'}, {1:'O'}]:
            with self.assertRaises(ExtractionError):
                check_labels(labels)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ExtractionError,'No local trained BERT checkpoint'):
                BertNER(ExtractionConfig(model_path=directory))

    def test_config_requires_no_api_key_and_validates_local_options(self):
        with patch.dict(os.environ,{},clear=True):
            self.assertEqual(ExtractionConfig.from_env().model_path,'models/bert-ner')
        for changes in [dict(device='remote'),dict(max_length=1024),dict(stride=512),dict(stride=-1)]:
            with self.assertRaises(ExtractionError):
                replace(ExtractionConfig(),**changes)

    def test_annotations_have_valid_offsets_and_no_nested_spans(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'data.jsonl'
            for entities in [[dict(start=0,end=5,category='symptom')],
                             [dict(start=0,end=4,category='symptom'),dict(start=2,end=5,category='diagnosis')]]:
                path.write_text(json.dumps(dict(id='x',text='cough',entities=entities))+'\n')
                if len(entities)==1:
                    records=load_annotations(str(path))
                    self.assertEqual(make_labels(records),['O','B-symptom','I-symptom'])
                else:
                    with self.assertRaises(ExtractionError):
                        load_annotations(str(path))

    def test_example_training_and_validation_are_disjoint(self):
        train=load_annotations('data/examples/ner_train.jsonl')
        val=load_annotations('data/examples/ner_validation.jsonl')
        self.assertFalse({r['text'] for r in train}&{r['text'] for r in val})
        self.assertFalse({r['id'] for r in train}&{r['id'] for r in val})
        self.assertTrue(set(make_labels(val))<=set(make_labels(train)))


HAS_BERT=bool(importlib.util.find_spec('torch') and importlib.util.find_spec('transformers'))


@unittest.skipUnless(HAS_BERT,'Install PyTorch and Transformers for local model smoke tests')
class LocalBertTests(unittest.TestCase):
    """Tiny random BERT fixtures test mechanics only, not model accuracy."""
    def setUp(self):
        import torch
        from transformers import BertConfig, BertModel, BertTokenizerFast
        torch.set_num_threads(2)
        self.directory=tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root=Path(self.directory.name)
        self.base=self.root/'base'
        self.base.mkdir()
        vocabulary=['[PAD]','[UNK]','[CLS]','[SEP]','[MASK]','cough','head','##ache','.','i','have','a','fever']
        (self.base/'vocab.txt').write_text('\n'.join(vocabulary)+'\n')
        self.tokenizer=BertTokenizerFast(vocab_file=str(self.base/'vocab.txt'),do_lower_case=True)
        self.tokenizer.save_pretrained(str(self.base))
        config=BertConfig(vocab_size=len(vocabulary),hidden_size=16,num_hidden_layers=1,
                          num_attention_heads=2,intermediate_size=32,max_position_embeddings=64)
        BertModel(config).save_pretrained(str(self.base))

    def test_untrained_base_is_rejected_instead_of_random_head_inference(self):
        with self.assertRaisesRegex(ExtractionError,'not an untrained base model'):
            BertNER(ExtractionConfig(model_path=str(self.base),max_length=32,stride=8,device='cpu'))

    def test_long_turn_uses_windows_without_truncation_or_duplicates(self):
        import torch
        from transformers import BertConfig, BertForTokenClassification
        path=self.root/'fixture'
        labels=['O','B-symptom','I-symptom']
        config=BertConfig.from_pretrained(str(self.base),num_labels=3,id2label=dict(enumerate(labels)),label2id={v:k for k,v in enumerate(labels)})
        config.claim_ner_trained=True  # Controlled fixture, not a real trained clinical model.
        model=BertForTokenClassification(config)
        with torch.no_grad():
            model.classifier.weight.zero_()
            model.classifier.bias.copy_(torch.tensor([0.,10.,0.]))
        model.save_pretrained(str(path))
        self.tokenizer.save_pretrained(str(path))
        extraction_config=ExtractionConfig(model_path=str(path),max_length=16,stride=4,device='cpu')
        text=' '.join(['cough']*80)
        findings=extract_information([Turn('long','patient',text)],config=extraction_config,backend=BertNER(extraction_config))
        self.assertEqual(len(findings),80)
        self.assertTrue(all(f.value=='cough' for f in findings))
        self.assertEqual(findings[-1].id,'f80')

    def test_subword_alignment_and_actual_training_save_reload(self):
        records=[dict(id='x',text='I have a headache.',entities=[dict(start=9,end=17,category='symptom')])]
        labels=['O','B-symptom','I-symptom']
        features=prepare_features(records,self.tokenizer,labels,max_length=32,stride=8)
        self.assertIn(1,features[0]['labels'])
        self.assertIn(2,features[0]['labels'])
        invalid=[dict(id='x',text='headache',entities=[dict(start=1,end=8,category='symptom')])]
        with self.assertRaises(ExtractionError):
            prepare_features(invalid,self.tokenizer,labels,max_length=32,stride=8)
        from scripts.train_ner import train
        args=Namespace(train='data/examples/ner_train.jsonl',validation='data/examples/ner_validation.jsonl',
                       base_model=str(self.base),output=str(self.root/'trained'),device='cpu',epochs=1,
                       batch_size=2,learning_rate=3e-5,max_length=32,stride=8,seed=42)
        result=train(args)
        self.assertEqual(result['train_records'],6)
        self.assertEqual(len(result['history']),1)
        self.assertTrue((Path(args.output)/'training_results.json').is_file())
        with self.assertRaisesRegex(ExtractionError,'empty output directory'):
            train(args)


class ExtractionMetricTests(unittest.TestCase):
    def test_duplicate_predictions_are_penalized_and_context_is_ignored(self):
        f=Finding('f1','symptom','fever',[Evidence('t1','No fever.')])
        result=evaluate_extraction([f,replace(f,id='f2')],[replace(f,id='gold',assertion='negated')])
        self.assertEqual(result['precision'],.5)
        self.assertEqual(result['recall'],1.)
        self.assertEqual(result['false_positives'],1.)

    def test_empty_cases_do_not_inflate_accuracy(self):
        self.assertEqual(evaluate_extraction([],[])['f1'],0.)

    def test_quote_metrics_are_separate_from_mention_metrics(self):
        f=Finding('f1','symptom','FEVER',[Evidence('t1','fever')])
        expected=replace(f,value='fever',evidence=[Evidence('t1','No fever.')])
        result=evaluate_extraction([f],[expected])
        self.assertEqual(result['f1'],1.)
        self.assertEqual(result['evidence_precision'],0.)


if __name__=='__main__':
    unittest.main()
