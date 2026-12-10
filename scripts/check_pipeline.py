"""Run the integrated pipeline with explicit model/rule mode and no training."""
from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from claim_app.pipeline import run_pipeline


def missing_context_files(directory):
    missing=[]
    for task in ['assertion','timing','subject']:
        folder=Path(directory)/task
        if not (folder/'config.json').is_file():
            missing.append(str(folder/'config.json'))
        if not any((folder/name).is_file() for name in ['model.safetensors','pytorch_model.bin']):
            missing.append(str(folder/'model.safetensors')+' (or pytorch_model.bin)')
    return missing


@contextmanager
def settings(values):
    previous={key:os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key,value in previous.items():
            if value is None:
                os.environ.pop(key,None)
            else:
                os.environ[key]=value


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True,help='UTF-8 transcript')
    parser.add_argument('--model-path',default='models/bert-synthea')
    parser.add_argument('--context-dir',default='checkpoints/context')
    parser.add_argument('--context-backend',choices=['distilbert','rules'],default='distilbert',help='Strict learned-model mode by default; no automatic rule fallback')
    parser.add_argument('--output',default='output/integration/pipeline_result.json')
    args=parser.parse_args()
    try:
        output=Path(args.output)
        if output.exists():
            raise ValueError('Choose a new output path to preserve the previous run.')
        if args.context_backend=='distilbert':
            missing=missing_context_files(args.context_dir)
            if missing:
                raise ValueError('Member B model files are missing. Receive the trained folders from your teammate:\n'+'\n'.join(missing))
        text=Path(args.input).read_text(encoding='utf-8')
        with settings({'NLP_MODEL_PATH':args.model_path,
                       'CLAIM_CONTEXT_BACKEND':args.context_backend,
                       'CLAIM_CONTEXT_CHECKPOINT_DIR':args.context_dir}):
            result=run_pipeline(text)
        payload=dict(context_backend=args.context_backend,
                     run_kind='real_A_plus_rule_baseline' if args.context_backend=='rules' else 'local_A_and_B_clinical_models',
                     model_path=args.model_path,context_directory=args.context_dir,
                     transcript=text,result=asdict(result))
        output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(json.dumps({'output':str(output),'context_backend':args.context_backend,
                          'findings':len(result.findings),'issues':len(result.issues),
                          'populated_fields':[{ 'box':f.box,'key':f.key,'value':f.value} for f in result.fields if f.value]},ensure_ascii=False,indent=2))
    except (ValueError,OSError,ImportError) as exc:
        print(f'Pipeline check failed: {exc}',file=sys.stderr)
        return 1
    return 0


if __name__=='__main__':
    raise SystemExit(main())
