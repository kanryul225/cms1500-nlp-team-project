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
    # Keep programmatic callers compatible with options added for admin NER.
    args = argparse.Namespace(**{'expand_labels': False, 'freeze_layers': 0, **vars(args)})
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
    if (output / 'config.json').is_file() or (output / 'model.safetensors').is_file():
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
        if parent_labels != labels and not args.expand_labels:
            raise ExtractionError('Continuing a trained NER checkpoint requires the identical label vocabulary and order.')
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True, trust_remote_code=False)
    if not tokenizer.is_fast:
        raise ExtractionError("A fast tokenizer is required for source span alignment.")
    train_features = prepare_features(training, tokenizer, labels, args.max_length, args.stride)
    validation_features = prepare_features(validation, tokenizer, labels, args.max_length, args.stride)
    # A new task-specific classification head is intentional during training.
    label2id = {label: i for i, label in enumerate(labels)}
    model = AutoModelForTokenClassification.from_pretrained(
        args.base_model, num_labels=len(labels), id2label=dict(enumerate(labels)),
        label2id=label2id, ignore_mismatched_sizes=True, trust_remote_code=False,
    )
    if args.expand_labels and getattr(base_config, 'claim_ner_trained', False):
        parent = AutoModelForTokenClassification.from_pretrained(args.base_model, local_files_only=True, trust_remote_code=False)
        parent_labels = [parent.config.id2label[i] for i in range(parent.config.num_labels)]
        with torch.no_grad():
            for old_index, label in enumerate(parent_labels):
                if label in label2id:
                    model.classifier.weight[label2id[label]].copy_(parent.classifier.weight[old_index])
                    model.classifier.bias[label2id[label]].copy_(parent.classifier.bias[old_index])
        del parent
    if args.freeze_layers:
        for param in model.bert.embeddings.parameters():
            param.requires_grad = False
        for index, layer in enumerate(model.bert.encoder.layer):
            if index < args.freeze_layers:
                for param in layer.parameters():
                    param.requires_grad = False
    device = choose_device(torch, args.device)
    model.to(device)
    collate = DataCollatorForTokenClassification(tokenizer)
    loader = DataLoader(train_features, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    validation_loader = DataLoader(validation_features, batch_size=args.batch_size, collate_fn=collate)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.learning_rate)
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
        output.mkdir(parents=True, exist_ok=True)
        tokenizer.save_pretrained(str(output))
        encoder_tail = {}
        if args.freeze_layers:
            for index, layer in enumerate(model.bert.encoder.layer):
                if index >= args.freeze_layers:
                    encoder_tail[str(index)] = {k: v.detach().cpu().contiguous() for k, v in layer.state_dict().items()}
        torch.save({
            'classifier': {k: v.detach().cpu().contiguous() for k, v in model.classifier.state_dict().items()},
            'encoder_tail': encoder_tail,
            'freeze_layers': args.freeze_layers,
            'labels': labels,
            'id2label': dict(enumerate(labels)),
            'label2id': {label: i for i, label in enumerate(labels)},
            'selected_epoch': epoch + 1,
            'base_model': str(args.base_model),
            'categories': sorted({e['category'] for r in training for e in r['entities']}),
            'train_loss': total / len(loader),
        }, output / 'admin_head.pt')
        print(json.dumps(dict(phase='saved_head', epoch=epoch + 1)), file=sys.stderr, flush=True)
        if args.expand_labels:
            selected_epoch = epoch + 1
            history.append(dict(epoch=epoch + 1, train_loss=total / len(loader)))
            continue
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
        history.append(row)
        print(json.dumps(row), file=sys.stderr, flush=True)
    print(json.dumps(dict(phase='saving', selected_epoch=selected_epoch)), file=sys.stderr, flush=True)
    del optimizer
    model.config.claim_ner_selected_epoch = selected_epoch
    model.config.claim_ner_trained = True
    model.config.claim_ner_base_model = str(args.base_model)
    model.config.claim_ner_categories = sorted({e['category'] for r in training for e in r['entities']})
    if args.expand_labels and (output / 'admin_head.pt').is_file():
        result = dict(base_model=str(args.base_model), model_path=str(output), device=str(device),
                      train_records=len(training), validation_records=len(validation),
                      seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
                      learning_rate=args.learning_rate, max_length=args.max_length, stride=args.stride,
                      labels=labels, history=history, selected_epoch=selected_epoch,
                      selection_metric='minimum validation loss', expand_labels=True,
                      freeze_layers=args.freeze_layers, metrics=None, head='admin_head.pt')
        (output / 'training_results.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(result, indent=2))
        return result
    print(json.dumps(dict(phase='saving_weights')), file=sys.stderr, flush=True)
    model.to("cpu").save_pretrained(str(output), safe_serialization=True)
    print(json.dumps(dict(phase='saved')), file=sys.stderr, flush=True)
    del model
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
                  labels=labels, history=history, selected_epoch=selected_epoch, selection_metric='minimum validation loss',
                  expand_labels=args.expand_labels, freeze_layers=args.freeze_layers,
                  metrics=evaluate_extraction(predicted, expected))
    (output / 'training_results.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))
    return result


def materialize_head(args):
    """Write a full HF checkpoint from a compact admin_head.pt plus the base encoder."""
    try:
        import torch
        from transformers import AutoModelForTokenClassification
    except ImportError:
        raise ExtractionError("Install training dependencies with python -m pip install -r requirements.txt") from None
    output = Path(args.output)
    payload = torch.load(output / 'admin_head.pt', map_location='cpu', weights_only=True)
    labels = payload['labels']
    id2label = {i: label for i, label in enumerate(labels)}
    model = AutoModelForTokenClassification.from_pretrained(
        payload.get('base_model', args.base_model), num_labels=len(labels),
        id2label=id2label, label2id={label: i for i, label in enumerate(labels)},
        ignore_mismatched_sizes=True, trust_remote_code=False, local_files_only=True,
    )
    model.classifier.load_state_dict(payload['classifier'])
    for index, state in payload.get('encoder_tail', {}).items():
        model.bert.encoder.layer[int(index)].load_state_dict(state)
    model.config.claim_ner_trained = True
    model.config.claim_ner_selected_epoch = payload.get('selected_epoch')
    model.config.claim_ner_base_model = str(payload.get('base_model', args.base_model))
    model.config.claim_ner_categories = payload.get('categories', [])
    model.to('cpu').save_pretrained(str(output), safe_serialization=True)
    print(json.dumps(dict(phase='materialized', model_path=str(output), labels=len(labels))), flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description="Fine-tune BERT NER; the first base-model download requires internet access.")
    parser.add_argument('--train', help='Reviewed training JSONL')
    parser.add_argument('--validation', help='Disjoint development/validation JSONL, not the final held-out test set')
    parser.add_argument('--materialize-head', action='store_true',
                        help='Build a full checkpoint from output/admin_head.pt and the base encoder.')
    parser.add_argument('--base-model', default='google-bert/bert-base-uncased')
    parser.add_argument('--output', default='models/bert-ner')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--learning-rate', type=float, default=3e-5)
    parser.add_argument('--max-length', type=int, default=512)
    parser.add_argument('--stride', type=int, default=128)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--expand-labels', action='store_true',
                        help='Allow a trained NER checkpoint to grow a new label set; overlapping classifier rows are copied.')
    parser.add_argument('--freeze-layers', type=int, default=0,
                        help='Freeze BERT embeddings plus this many encoder layers (0 trains the full stack).')
    args = parser.parse_args()
    try:
        if args.materialize_head:
            materialize_head(args)
        else:
            if not args.train or not args.validation:
                parser.error('--train and --validation are required unless --materialize-head is set.')
            train(args)
    except (ValueError, OSError) as exc:
        print(f'Training failed: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
