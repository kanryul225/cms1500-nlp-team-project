"""Score Part B DistilBERT heads on a labeled split.

Training and checkpoint selection must use train/validation only. Run this on
``test`` once to report Macro-F1, example counts, and wrong decisions.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score

from claim_app.context import ASSERTION_LABELS, SUBJECT_LABELS, TIMING_LABELS
from claim_app.context_data import examples_for_split, format_context_text
from claim_app.distilbert import DistillBERT, predict_label_ids

TASKS = {
    "assertion": ASSERTION_LABELS,
    "timing": TIMING_LABELS,
    "subject": SUBJECT_LABELS,
}


def _texts(examples: list[dict]) -> list[str]:
    return [
        format_context_text(
            category=ex["category"],
            value=ex["value"],
            speaker=ex["speaker"],
            quote=ex["quote"],
            turn=ex["turn"],
        )
        for ex in examples
    ]


def _score_task(
    task: str,
    labels: tuple[str, ...],
    examples: list[dict],
    predicted: list[str],
) -> dict:
    gold = [ex[task] for ex in examples]
    label_list = list(labels)
    return {
        "task": task,
        "n": len(examples),
        "label_counts": dict(Counter(gold)),
        "macro_precision": float(
            precision_score(gold, predicted, labels=label_list, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(gold, predicted, labels=label_list, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(gold, predicted, labels=label_list, average="macro", zero_division=0)
        ),
        "per_class": classification_report(
            gold,
            predicted,
            labels=label_list,
            output_dict=True,
            zero_division=0,
        ),
    }


def _errors(
    examples: list[dict],
    predicted_by_task: dict[str, list[str]],
    limit: int,
) -> list[dict]:
    rows = []
    for i, ex in enumerate(examples):
        wrong = {
            task: {"gold": ex[task], "predicted": predicted_by_task[task][i]}
            for task in TASKS
            if predicted_by_task[task][i] != ex[task]
        }
        if not wrong:
            continue
        rows.append(
            {
                "id": ex["id"],
                "conversation_id": ex["conversation_id"],
                "category": ex["category"],
                "value": ex["value"],
                "speaker": ex["speaker"],
                "quote": ex["quote"],
                "turn": ex["turn"],
                "wrong": wrong,
            }
        )
    rows.sort(key=lambda row: (-len(row["wrong"]), row["id"]))
    return rows[:limit]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test", choices=["train", "validation", "test"])
    parser.add_argument("--checkpoint-dir", default="checkpoints/context")
    parser.add_argument("--output-dir", default="output/context_eval")
    parser.add_argument("--error-limit", type=int, default=5)
    args = parser.parse_args()

    examples = examples_for_split(args.split)
    if not examples:
        raise SystemExit(f"No examples in split {args.split!r}")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    texts = _texts(examples)
    predicted_by_task: dict[str, list[str]] = {}
    scores = []
    for task, labels in TASKS.items():
        task_dir = Path(args.checkpoint_dir) / task
        if not (task_dir / "config.json").is_file():
            raise FileNotFoundError(
                f"Missing {task} checkpoint in {task_dir}. Train with python3 -m scripts.train_context"
            )
        model, tokenizer = DistillBERT(task_dir, num_classes=len(labels)).get_tokenizer_and_model()
        model.to(device)
        ids = predict_label_ids(model, tokenizer, texts, device)
        predicted_by_task[task] = [
            labels[index] if 0 <= index < len(labels) else "unknown" for index in ids
        ]
        scores.append(_score_task(task, labels, examples, predicted_by_task[task]))

    wrong = _errors(examples, predicted_by_task, args.error_limit)
    payload = {
        "split": args.split,
        "n_examples": len(examples),
        "n_conversations": len({ex["conversation_id"] for ex in examples}),
        "target_macro_f1": 0.80,
        "scores": scores,
        "wrong_examples": wrong,
        "n_wrong_shown": len(wrong),
        "n_any_wrong": sum(
            1
            for i, ex in enumerate(examples)
            if any(predicted_by_task[task][i] != ex[task] for task in TASKS)
        ),
    }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / f"{args.split}_results.json"
    results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"split={args.split} n={payload['n_examples']} conversations={payload['n_conversations']}")
    print(f"{'task':<12} {'n':>4} {'macro-F1':>10}  target")
    for row in scores:
        mark = "ok" if row["macro_f1"] >= 0.80 else "below"
        print(f"{row['task']:<12} {row['n']:>4} {row['macro_f1']:>10.4f}  {mark}")
    print(f"wrote {results_path}")
    print(f"five wrong examples ({len(wrong)} shown):")
    for row in wrong:
        bits = ", ".join(
            f"{task}: {info['predicted']!r} vs {info['gold']!r}"
            for task, info in row["wrong"].items()
        )
        print(f"- {row['id']}: {row['quote']} [{bits}]")


if __name__ == "__main__":
    main()
