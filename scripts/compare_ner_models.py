"""Evaluate frozen old/new A checkpoints on identical, untouched inputs.

Call after model selection. Synthetic scores are not clinical accuracy claims.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import time

from claim_app.extraction import BertNER,ExtractionConfig,extract_information
from claim_app.ner_data import load_annotations
from claim_app.schema import Evidence,Finding,Turn
from evaluation.extraction_metrics import evaluate_extraction
from scripts.evaluate_ner import mismatch_items


def score_model(model_path,datasets):
    config=ExtractionConfig(model_path=model_path)
    backend=BertNER(config)
    reports={}
    for name,path in datasets.items():
        records=load_annotations(path)
        predicted_all=[];expected_all=[];errors=[]
        empty=0;empty_fp=0;partial=0;started=time.monotonic()
        for record in records:
            turn=Turn(record['id'],'unknown',record['text'])
            predicted=extract_information([turn],config=config,backend=backend)
            expected=[Finding(f'gold{i}',e['category'],turn.text[e['start']:e['end']],[Evidence(turn.id,turn.text,e['start'],e['end'])]) for i,e in enumerate(record['entities'])]
            predicted_all.extend(predicted);expected_all.extend(expected)
            if not expected:
                empty+=1;empty_fp+=bool(predicted)
            for f in predicted:
                e=f.evidence[0];a,b=e.start,e.end
                partial+=bool((a>0 and turn.text[a-1].isalnum() and turn.text[a].isalnum()) or (b<len(turn.text) and turn.text[b-1].isalnum() and turn.text[b].isalnum()))
            extra,missed=mismatch_items(predicted,expected)
            if extra or missed:
                compact=lambda fs:[{'category':f.category,'value':f.value,'start':f.evidence[0].start,'end':f.evidence[0].end} for f in fs]
                errors.append({'id':turn.id,'text':turn.text,'expected':compact(expected),'predicted':compact(predicted),'extra':compact(extra),'missed':compact(missed)})
        categories=sorted({f.category for f in expected_all+predicted_all})
        reports[name]={'records':len(records),'metrics':evaluate_extraction(predicted_all,expected_all),
                       'per_category':{c:evaluate_extraction([f for f in predicted_all if f.category==c],[f for f in expected_all if f.category==c]) for c in categories},
                       'no_entity_records':empty,'no_entity_records_with_false_positives':empty_fp,
                       'no_entity_false_positive_rate':empty_fp/empty if empty else None,
                       'partial_word_predictions':partial,'records_with_errors':len(errors),'errors':errors,
                       'elapsed_seconds':round(time.monotonic()-started,2),
                       'data_sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest()}
        print(model_path,name,json.dumps({k:v for k,v in reports[name].items() if k in {'records','metrics','no_entity_false_positive_rate','partial_word_predictions'}}),flush=True)
    weights=Path(model_path)/'model.safetensors'
    model_report={'model_path':model_path,'sha256':hashlib.sha256(weights.read_bytes()).hexdigest(),'datasets':reports}
    del backend
    gc.collect()
    import torch
    if torch.backends.mps.is_available():torch.mps.empty_cache()
    return model_report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--old',default='models/bert-synthea')
    p.add_argument('--new',default='models/bert-robust-v2')
    p.add_argument('--output',default='output/evaluation/robust-v2-comparison.json')
    a=p.parse_args()
    output=Path(a.output)
    if output.exists():raise ValueError('Comparison output already exists; preserve the original test report.')
    datasets={'new_synthetic_test':'data/robust_ner_v2/ner_test.jsonl',
              'authored_challenge':'data/regressions/ner_challenge_v2.jsonl',
              'original_synthetic_retention':'data/synthea_ner/ner_test.jsonl'}
    report={'scope':'Frozen raw A comparison after validation-based model selection. All sets are synthetic; the authored challenge shares task terms but not full training texts. No B, span repair, or mapping is included.',
            'old':score_model(a.old,datasets),'new':score_model(a.new,datasets)}
    report['improved_new_test_f1']=report['new']['datasets']['new_synthetic_test']['metrics']['f1']>report['old']['datasets']['new_synthetic_test']['metrics']['f1']
    report['improved_authored_challenge_f1']=report['new']['datasets']['authored_challenge']['metrics']['f1']>report['old']['datasets']['authored_challenge']['metrics']['f1']
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(report,indent=2)+'\n')
    print({'comparison':str(output),'improved_new_test_f1':report['improved_new_test_f1'],'improved_authored_challenge_f1':report['improved_authored_challenge_f1']})

if __name__=='__main__':main()
