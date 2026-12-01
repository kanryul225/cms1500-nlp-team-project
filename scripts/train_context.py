"""Fine-tune NLP_HW2 DistilBERT heads for assertion, timing, and subject."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd
import torch

from claim_app.context import ASSERTION_LABELS, SUBJECT_LABELS, TIMING_LABELS
from claim_app.context_data import context_examples, format_context_text
from claim_app.distilbert import Tester, Trainer

TASKS = {
    "assertion": ASSERTION_LABELS,
    "timing": TIMING_LABELS,
    "subject": SUBJECT_LABELS,
}


def _frame(split: str, task: str) -> pd.DataFrame:
    rows = []
    for ex in context_examples():
        if ex["split"] != split:
            continue
        rows.append(
            {
                "review": format_context_text(
                    category=ex["category"],
                    value=ex["value"],
                    speaker=ex["speaker"],
                    quote=ex["quote"],
                    turn=ex["turn"],
                ),
                "sentiment": ex[task],
            }
        )
    return pd.DataFrame(rows)


def _class_weights(frame: pd.DataFrame, labels: tuple[str, ...]) -> list[float]:
    counts = frame["sentiment"].value_counts()
    n = max(len(frame), 1)
    k = len(labels)
    return [n / (k * max(int(counts.get(label, 0)), 1)) for label in labels]


def train_task(task: str, labels: tuple[str, ...], args: argparse.Namespace) -> dict:
    label_dict = {label: i for i, label in enumerate(labels)}
    save_path = str(Path(args.save_dir) / task)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    train_data = _frame("dev", task)
    options = {
        "batch_size": args.batch_size,
        "device": device,
        "train_data": train_data,
        "val_data": _frame("heldout", task),
        "save_path": save_path,
        "epochs": args.epochs,
        "training_type": args.training_type,
        "num_classes": len(labels),
        "label_dict": label_dict,
        "model_name": args.model_name,
        "lr": args.lr,
        "seed": args.seed,
        "class_weights": _class_weights(train_data, labels),
    }
    print(f"=== training {task} ({args.training_type}) on {device} ===")
    history = Trainer(options).execute()
    test_options = {
        "batch_size": args.batch_size,
        "device": device,
        "test_data": _frame("heldout", task),
        "save_path": save_path,
        "num_classes": len(labels),
        "label_dict": label_dict,
    }
    precision, recall, f1, loss = Tester(test_options).execute()
    return {
        "task": task,
        "labels": list(labels),
        "training_type": args.training_type,
        "history": history,
        "test": {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "loss": loss,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-dir", default="checkpoints/context")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--training-type",
        default="all_training",
        choices=["fully_frozen", "bottom_4_training", "top_4_training", "all_training"],
    )
    parser.add_argument("--model-name", default="distilbert-base-uncased")
    parser.add_argument("--task", choices=[*TASKS, "all"], default="all")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    results = []
    selected = TASKS if args.task == "all" else {args.task: TASKS[args.task]}
    for task, labels in selected.items():
        results.append(train_task(task, labels, args))
    summary_path = Path(args.save_dir) / "training_summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {summary_path}")


if __name__ == "__main__":
    main()
