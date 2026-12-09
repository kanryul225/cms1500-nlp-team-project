"""Evaluate a frozen local A checkpoint without training or calling Member B."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

from claim_app.extraction import BertNER, ExtractionConfig, extract_information
from claim_app.ner_data import load_annotations
from claim_app.schema import Evidence, Finding, Turn
from evaluation.metrics import evaluate_extraction


def _key(finding):
    return (finding.category, ' '.join(finding.value.casefold().split()),
            tuple(sorted({ev.turn_id for ev in finding.evidence})),
            finding.service_line, finding.diagnosis_slot)


def mismatch_items(predicted, expected):
    """Use the same multiset mention matching rule as the reported metric."""
    remaining = Counter(_key(f) for f in expected)
    extra = []
    for item in predicted:
        key = _key(item)
        if remaining[key]:
            remaining[key] -= 1
        else:
            extra.append(item)
    missing = []
    for item in expected:
        key = _key(item)
        if remaining[key]:
            remaining[key] -= 1
            missing.append(item)
    return extra, missing


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def evaluate(args):
    output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use an empty output directory to preserve earlier evaluation results.')
    records = load_annotations(args.data)
    config = ExtractionConfig(model_path=args.model_path, device=args.device)
    backend = BertNER(config)
    model_path = Path(args.model_path)
    weights = model_path / 'model.safetensors'
    if not weights.is_file():
        raise ValueError('Expected the saved safetensors checkpoint from train_ner.')
    frozen_sha = _sha256(weights)
    original_stat = weights.stat()
    predicted_all, expected_all, errors, predictions = [], [], [], []
    started = time.perf_counter()
    from tqdm import tqdm
    for record in tqdm(records, desc='Evaluating saved BERT', unit='utterance', file=sys.stderr):
        turn = Turn(record['id'], 'unknown', record['text'])
        predicted = [replace(f, id=f"{record['id']}_{f.id}") for f in extract_information([turn], config=config, backend=backend)]
        expected = [Finding(id=f"{record['id']}_gold{i+1}", category=entity['category'],
                            value=record['text'][entity['start']:entity['end']],
                            evidence=[Evidence(turn.id, turn.text, entity['start'], entity['end'])])
                    for i, entity in enumerate(record['entities'])]
        predicted_all.extend(predicted)
        expected_all.extend(expected)
        extra, missing = mismatch_items(predicted, expected)
        compact = lambda f: dict(category=f.category, value=f.value,
                                 start=f.evidence[0].start, end=f.evidence[0].end)
        if extra or missing:
            errors.append(dict(id=record['id'], text=record['text'],
                               expected=[compact(f) for f in expected],
                               predicted=[compact(f) for f in predicted],
                               incorrectly_extracted=[compact(f) for f in extra],
                               missed=[compact(f) for f in missing]))
        predictions.append(dict(id=record['id'], findings=[asdict(f) for f in predicted]))
    if (weights.stat().st_size, weights.stat().st_mtime_ns) != (original_stat.st_size, original_stat.st_mtime_ns):
        raise ValueError('The model changed during evaluation; results were not saved.')
    categories = sorted({f.category for f in expected_all + predicted_all})
    report = dict(model_path=args.model_path, data=args.data,
                  checkpoint_sha256=frozen_sha, data_sha256=_sha256(args.data),
                  device=backend.device, evaluated_utterances=len(records),
                  elapsed_seconds=round(time.perf_counter()-started,3),
                  metrics=evaluate_extraction(predicted_all,expected_all),
                  per_category={category:evaluate_extraction([f for f in predicted_all if f.category==category],
                                                            [f for f in expected_all if f.category==category]) for category in categories},
                  utterances_with_errors=len(errors),
                  note='Frozen A-only evaluation on template-derived synthetic held-out utterances. No training occurred; this is not a clinical accuracy estimate.')
    training_report = model_path/'training_results.json'
    if training_report.is_file():
        report['previous_validation_metrics'] = json.loads(training_report.read_text()).get('metrics')
    output.mkdir(parents=True, exist_ok=True)
    for name, payload in [('metrics.json',report),('errors.json',errors),('five_errors.json',errors[:5])]:
        (output/name).write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (output/'predictions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in predictions),encoding='utf-8')
    print(json.dumps({'metrics':report['metrics'],'utterances_with_errors':len(errors),'output_dir':str(output)},indent=2))
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path',default='models/bert-synthea')
    parser.add_argument('--data',default='data/synthea_ner/ner_test.jsonl')
    parser.add_argument('--output-dir',default='output/evaluation/bert-synthea-test')
    parser.add_argument('--device',choices=['auto','cpu','cuda','mps'],default='auto')
    args=parser.parse_args()
    try:
        evaluate(args)
    except (ValueError,OSError,ImportError) as exc:
        print(f'Evaluation failed: {exc}',file=sys.stderr)
        return 1
    return 0


if __name__=='__main__':
    raise SystemExit(main())
