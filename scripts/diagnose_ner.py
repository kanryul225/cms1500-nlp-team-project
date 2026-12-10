"""Inspect frozen raw A predictions and corpus coverage without training.

This diagnostic bypasses B, span repair, mapping, and the web UI. Hand-written
probes are explanatory cases, not an unbiased clinical performance benchmark.
"""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re

from claim_app.extraction import BertNER, ExtractionConfig, extract_information
from claim_app.schema import Turn


def summary(values):
    ordered=sorted(values)
    return {name: ordered[round((len(ordered)-1)*fraction)] for name,fraction in [('min',0),('p50',.5),('p95',.95),('max',1)]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path',default='models/bert-synthea')
    parser.add_argument('--output',default='output/audit/ner_diagnosis.json')
    parser.add_argument('--data-dir',default='data/synthea_ner')
    args=parser.parse_args()
    config=ExtractionConfig(model_path=args.model_path)
    backend=BertNER(config)
    inventories={}
    coverage={}
    patterns={
        'formatted_phone':r'(?:\(\d{3}\)\s*\d{3}[- ]\d{4}|\b\d{3}-\d{3}-\d{4}\b)',
        'currency_amount':r'\$\s*\d|\bUSD\s+\d',
        'insurance_id_example':r'\b[A-Z]{2,}-\d{4,}\b',
        'named_month_complete_date':r'\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+\d{1,2}(?:st|nd|rd|th)?[,]?\s+\d{4}\b',
    }
    for split in ('train','validation','test'):
        rows=[json.loads(line) for line in (Path(args.data_dir)/f'ner_{split}.jsonl').read_text().splitlines() if line.strip()]
        encoded=backend.tokenizer([r['text'] for r in rows],add_special_tokens=True,truncation=False)
        spans=Counter()
        states=Counter()
        dates=Counter()
        ids=set()
        for row in rows:
            for e in row['entities']:
                value=row['text'][e['start']:e['end']]
                spans[e['category']]+=1
                if e['category']=='patient_state':states[value]+=1
                if e['category']=='birth_date':dates['ISO_date' if re.fullmatch(r'\d{4}-\d{2}-\d{2}',value) else 'other']+=1
        inventories[split]={'records':len(rows),'wordpiece_lengths':summary([len(x) for x in encoded['input_ids']]),'records_over_512':sum(len(x)>512 for x in encoded['input_ids']),
                           'entities_per_record':dict(Counter(len(r['entities']) for r in rows)), 'category_mentions':dict(spans),'state_values':dict(states),'birth_date_formats':dict(dates)}
        coverage[split]={name:sum(bool(re.search(pattern,r['text'],re.I if name=='named_month_complete_date' else 0)) for r in rows) for name,pattern in patterns.items()}
    probes=[
        ('patient_name','My name is Maria Bennett.'),
        ('phone','My phone number is 585-555-0146.'),
        ('old_insurance','My old member ID was EXC-110245. That card is no longer valid.'),
        ('charge','The documented charge for this visit is $175.00.'),
        ('procedure','I had an appendectomy in 2012.'),
        ('family_clinic',"My mother's clinic is Westside Rheumatology. I do not receive care there."),
        ('iso_demographics','My birth date is 1987-11-06, and my recorded sex is F.'),
        ('named_demographics','My birth date is November 6, 1987, and my recorded sex is F.'),
        ('new_address','My current mailing address is 86 Maple Road, Apt 4B, Rochester, NY 14620.'),
    ]
    turns=[Turn(f'probe{i}','patient',text) for i,(_,text) in enumerate(probes)]
    surrounding=[Turn(f'context{i}', 'doctor', 'Please wait while we review the visit information.') for i in range(80)]
    dialogue=surrounding[:40]+turns+surrounding[40:]
    combined=extract_information(dialogue,config=config,backend=backend)
    predictions=[]
    equality=[]
    for (name,text),turn in zip(probes,turns):
        raw=extract_information([turn],config=config,backend=backend)
        inside=[f for f in combined if f.evidence[0].turn_id==turn.id]
        signature=lambda fs:[(f.category,f.value,f.evidence[0].start,f.evidence[0].end) for f in fs]
        equality.append(signature(raw)==signature(inside))
        token_labels=backend.predict(text)
        tokenized=backend.tokenizer(text,return_offsets_mapping=True)
        tokens={tuple(offset):token for token,offset in zip(backend.tokenizer.convert_ids_to_tokens(tokenized['input_ids']),tokenized['offset_mapping'])}
        predictions.append({'case':name,'text':text,'wordpieces':len(tokenized['input_ids']), 'same_when_other_turns_added':equality[-1],
                            'findings':[asdict(f) for f in raw],
                            'token_predictions':[{'text':text[start:end],'wordpiece':tokens.get((start,end)), 'label':label,'start':start,'end':end} for start,end,label in token_labels]})
    # Batch size is one utterance in production: surrounding dialogue turns
    # never reach A. Contrast with an artificial single long utterance.
    long_text=' '.join(t.text for t in turns)
    merged=extract_information([Turn('merged','patient',long_text)],config=config,backend=backend)
    model_file=Path(args.model_path)/'model.safetensors'
    result={'scope':'Frozen raw A only; no B, repair, mapping, training, or held-out tuning.',
            'checkpoint_sha256':hashlib.sha256(model_file.read_bytes()).hexdigest(),
            'corpus':inventories,'coverage':coverage,
            'independent_turn_comparison':{'compared':len(equality),'identical':sum(equality),'surrounding_turns':len(surrounding),'total_dialogue_turns':len(dialogue)},
            'probes':predictions,
            'artificial_merged_turn':{'wordpieces':len(backend.tokenizer(long_text)['input_ids']),'note':'This concatenated input is NOT how the web pipeline calls A.','findings':[asdict(f) for f in merged]},
            'training_results':json.loads((Path(args.model_path)/'training_results.json').read_text())}
    path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'corpus':inventories,'coverage':coverage,'independent_turn_comparison':result['independent_turn_comparison'],
                      'probes':[{'case':r['case'],'wordpieces':r['wordpieces'],'findings':[(f['category'],f['value']) for f in r['findings']]} for r in predictions]},indent=2))

if __name__=='__main__':main()
