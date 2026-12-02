"""Run Member A's local BERT only: python -m scripts.extract --input text.txt."""
import argparse
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

from claim_app.extraction import ExtractionConfig, extract_information
from claim_app.preprocess import preprocess_transcript


def main() -> int:
    parser = argparse.ArgumentParser(description='Extract candidates with a local fine-tuned BERT checkpoint; Member B is not called.')
    parser.add_argument('--input', required=True, help='UTF-8 transcript file; - reads stdin')
    parser.add_argument('--output', help='Output JSON file; defaults to stdout')
    parser.add_argument('--model-path', help='Overrides NLP_MODEL_PATH')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'])
    args = parser.parse_args()
    try:
        text = sys.stdin.read() if args.input == '-' else Path(args.input).read_text(encoding='utf-8')
        turns = preprocess_transcript(text)
        config = ExtractionConfig.from_env()
        if args.model_path:
            config = replace(config, model_path=args.model_path)
        if args.device:
            config = replace(config, device=args.device)
        started = time.perf_counter()
        findings = extract_information(turns, config=config)
        payload = dict(model_path=config.model_path, backend='local_bert_ner',
                       elapsed_seconds=round(time.perf_counter() - started, 4),
                       findings=[asdict(f) for f in findings])
        content = json.dumps(payload, ensure_ascii=False, indent=2) + '\n'
        if args.output:
            Path(args.output).write_text(content, encoding='utf-8')
        else:
            print(content, end='')
    except (ValueError, OSError) as exc:
        print(f'Extraction failed: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
