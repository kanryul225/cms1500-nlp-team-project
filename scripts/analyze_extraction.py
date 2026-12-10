"""Run controlled wording and numeric-role probes on a frozen extractor.

These explanatory probes reuse inspected examples and are not an independent
accuracy benchmark. Context classification, span repair, and mapping are bypassed.
"""
import argparse
import json
from pathlib import Path

from claim_app.extraction import BertNER, ExtractionConfig, extract_information
from claim_app.schema import Turn

PROBES = [
    'DOB 1983-07-09. I am female.',
    'My date of birth is 1983-07-09. I am female.',
    'Our policy expires on 2031-10-15. That is an insurance deadline.',
    'My service date is 2031-10-15.',
    'My birth date is July 9th, 1983.',
    'I was born on July 9th, 1983; the last digits of my telephone are 1983.',
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', default='models/bert-robust-v2')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='cpu')
    parser.add_argument('--output', default='output/runs/controlled-probes.json')
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        parser.error('Choose a new output path to preserve the previous run.')
    config = ExtractionConfig(model_path=args.model_path, device=args.device)
    backend = BertNER(config)
    rows = []
    for index, text in enumerate(PROBES):
        findings = extract_information([Turn(str(index), 'patient', text)], config=config, backend=backend)
        rows.append({'input': text, 'output': [{'category': f.category, 'value': f.value} for f in findings]})
    report = {
        'model': args.model_path,
        'scope': 'Post-evaluation explanatory probes of frozen raw A. No B, repair, mapping or training. Not an independent test benchmark.',
        'probes': rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
