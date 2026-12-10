"""Fine-tune a local BERT token classifier from reviewed character-span JSONL."""
import argparse
import json
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

from claim_app.extraction import BertNER, ExtractionConfig, ExtractionError, choose_device, extract_information
from claim_app.ner_data import load_annotations, make_labels, prepare_features
from claim_app.schema import Evidence, Finding, Turn
from evaluation.extraction_metrics import evaluate_extraction


def train(args):
    try:
        import torch
        from torch.utils.data import DataLoader
        from transformers import AutoConfig, AutoModelForTokenClassification, AutoTokenizer, DataCollatorForTokenClassification
    except ImportError:
        raise ExtractionError("Install training dependencies with python -m pip install -r requirements.txt") from None
    config = ExtractionConfig(model_path=args.output, device=args.device,
                              max_length=args.max_length, stride=args.stride)
    if args.epochs < 1 or args.batch_size < 1 or not 0 < args.learning_rate < 1:
        raise ExtractionError("Use positive epochs/batch size and a learning rate between 0 and 1.")
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise ExtractionError("Choose an empty output directory; existing model files will not be overwritten.")
    training = load_annotations(args.train)
    validation = load_annotations(args.validation)
    if {r['id'] for r in training} & {r['id'] for r in validation} or {r['text'] for r in training} & {r['text'] for r in validation}:
        raise ExtractionError("Training and validation must have disjoint record IDs and texts.")
    labels = make_labels(training)
    if {e['category'] for r in validation for e in r['entities']} - {e['category'] for r in training for e in r['entities']}:
        raise ExtractionError("Validation includes categories absent from training; revise the data split.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    base_config = AutoConfig.from_pretrained(args.base_model, trust_remote_code=False)
    if base_config.model_type != "bert":
        raise ExtractionError("Select a BERT base checkpoint, such as google-bert/bert-base-uncased.")
    if args.max_length > base_config.max_position_embeddings:
        raise ExtractionError("max-length exceeds the base model's positional capacity.")
    if getattr(base_config, 'claim_ner_trained', False):
        parent_labels = [base_config.id2label[i] for i in range(len(base_config.id2label))]
        if parent_labels != labels:
            raise ExtractionError('Continuing a trained NER checkpoint requires the identical label vocabulary and order.')
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True, trust_remote_code=False)
    if not tokenizer.is_fast:
        raise ExtractionError("A fast tokenizer is required for source span alignment.")
    train_features = prepare_features(training, tokenizer, labels, args.max_length, args.stride)
    validation_features = prepare_features(validation, tokenizer, labels, args.max_length, args.stride)
    # A new task-specific classification head is intentional during training.
    model = AutoModelForTokenClassification.from_pretrained(
        args.base_model, num_labels=len(labels), id2label=dict(enumerate(labels)),
        label2id={label: i for i, label in enumerate(labels)},
        ignore_mismatched_sizes=True, trust_remote_code=False,
    )
    device = choose_device(torch, args.device)
    model.to(device)
    collate = DataCollatorForTokenClassification(tokenizer)
    loader = DataLoader(train_features, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    validation_loader = DataLoader(validation_features, batch_size=args.batch_size, collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    history = []
    best_loss, selected_epoch = float('inf'), None
    best_state = None
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        epoch_started = time.monotonic()
        for step, batch in enumerate(loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise ExtractionError("Training produced a nonfinite loss; no checkpoint was marked trained.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach().cpu())
            if step == 1 or step % 50 == 0 or step == len(loader):
                print(json.dumps(dict(phase='training', epoch=epoch + 1, step=step,
                                      steps=len(loader), elapsed_seconds=round(time.monotonic()-epoch_started, 1),
                                      running_loss=total/step)), file=sys.stderr, flush=True)
        model.eval()
        validation_total = 0.0
        with torch.inference_mode():
            for batch in validation_loader:
                loss = model(**{k: v.to(device) for k, v in batch.items()}).loss
                validation_total += float(loss.cpu())
        row = dict(epoch=epoch + 1, train_loss=total / len(loader), validation_loss=validation_total / len(validation_loader))
        if not torch.isfinite(torch.tensor(row['validation_loss'])):
            raise ExtractionError("Validation produced a nonfinite loss; no checkpoint was marked trained.")
        if row['validation_loss'] < best_loss:
            best_loss, selected_epoch = row['validation_loss'], epoch + 1
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        history.append(row)
        print(json.dumps(row), file=sys.stderr)
    model.load_state_dict(best_state)
    del best_state
    model.config.claim_ner_selected_epoch = selected_epoch
    model.config.claim_ner_trained = True
    model.config.claim_ner_base_model = str(args.base_model)
    model.config.claim_ner_categories = sorted({e['category'] for r in training for e in r['entities']})
    output.mkdir(parents=True, exist_ok=True)
    model.to("cpu").save_pretrained(str(output), safe_serialization=True)
    tokenizer.save_pretrained(str(output))
    backend = BertNER(config)
    predicted, expected = [], []
    for record in validation:
        turn = Turn(record['id'], 'unknown', record['text'])
        predicted.extend(extract_information([turn], config=config, backend=backend))
        for entity in record['entities']:
            expected.append(Finding(id=f"gold{len(expected) + 1}", category=entity['category'],
                                    value=record['text'][entity['start']:entity['end']],
                                    evidence=[Evidence(turn.id, turn.text)]))
    result = dict(base_model=str(args.base_model), model_path=str(output), device=device,
                  train_records=len(training), validation_records=len(validation),
                  seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
                  learning_rate=args.learning_rate, max_length=args.max_length, stride=args.stride,
                  labels=labels, history=history, selected_epoch=selected_epoch, selection_metric='minimum validation loss', metrics=evaluate_extraction(predicted, expected))
    (output / 'training_results.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description="Fine-tune BERT NER; the first base-model download requires internet access.")
    parser.add_argument('--train', required=True, help='Reviewed training JSONL')
    parser.add_argument('--validation', required=True, help='Disjoint development/validation JSONL, not the final held-out test set')
    parser.add_argument('--base-model', default='google-bert/bert-base-uncased')
    parser.add_argument('--output', default='models/bert-ner')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--learning-rate', type=float, default=3e-5)
    parser.add_argument('--max-length', type=int, default=512)
    parser.add_argument('--stride', type=int, default=128)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    try:
        train(args)
    except (ValueError, OSError) as exc:
        print(f'Training failed: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
