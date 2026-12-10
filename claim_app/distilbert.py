"""DistilBERT sequence classification from NLP_HW2, reused for context labels.

The class names, freeze settings, tokenization (max 512), padding mask, and
per-batch precision/recall/F1 follow CSE 354 Assignment 2. Trainer.execute()
is included so checkpoints can be saved outside the homework notebook.
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_score, recall_score
from torch.nn.utils.rnn import pad_sequence
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset, TensorDataset
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_MODEL_NAME = "distilbert-base-uncased"
DEFAULT_LABEL_DICT = {"positive": 1, "negative": 0}

TRAINING_LAYERS = {
    "fully_frozen": [],
    "bottom_4_training": [0, 1, 2, 3],
    "top_4_training": [2, 3, 4, 5],
    "all_training": None,
}


def _classification_scores(preds, labels, num_classes: int) -> tuple[float, float, float]:
    pred_flat = np.argmax(preds, axis=1).flatten()
    labels_flat = labels.flatten()
    average = "binary" if num_classes == 2 else "macro"
    return (
        precision_score(labels_flat, pred_flat, average=average, zero_division=0),
        recall_score(labels_flat, pred_flat, average=average, zero_division=0),
        f1_score(labels_flat, pred_flat, average=average, zero_division=0),
    )


class DistillBERT:
    def __init__(self, model_name: str = DEFAULT_MODEL_NAME, num_classes: int = 2, *, local_files_only: bool = False):
        self.model, info = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=num_classes, local_files_only=local_files_only,
            output_loading_info=True, trust_remote_code=False,
        )
        if local_files_only and (info.get("missing_keys") or info.get("mismatched_keys")):
            raise ValueError("The local context checkpoint is incomplete; random initialized weights are not accepted.")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only, trust_remote_code=False)

    def get_tokenizer_and_model(self):
        return self.model, self.tokenizer


class DatasetLoader(Dataset):
    def __init__(
        self,
        data: pd.DataFrame,
        tokenizer,
        text_col: str = "review",
        label_col: str = "sentiment",
        label_dict: dict[str, int] | None = None,
    ):
        self.data = data
        self.tokenizer = tokenizer
        self.text_col = text_col
        self.label_col = label_col
        self.label_dict = label_dict or dict(DEFAULT_LABEL_DICT)

    def tokenize_data(self):
        tokens = []
        labels = []
        review_list = self.data[self.text_col].to_list()
        label_list = self.data[self.label_col].to_list()

        for review, label in tqdm(zip(review_list, label_list), total=len(review_list)):
            encoded = self.tokenizer(
                review, add_special_tokens=True, truncation=True, max_length=512
            )
            tokens.append(torch.tensor(encoded["input_ids"], dtype=torch.long))
            labels.append(self.label_dict[label])

        tokens = pad_sequence(tokens, batch_first=True)
        labels = torch.tensor(labels)
        return TensorDataset(tokens, labels)

    def get_data_loaders(self, batch_size: int = 32, shuffle: bool = True):
        processed_dataset = self.tokenize_data()
        return DataLoader(processed_dataset, shuffle=shuffle, batch_size=batch_size)


class Trainer:
    def __init__(self, options: dict[str, Any]):
        self.device = options["device"]
        self.train_data = options["train_data"]
        self.val_data = options["val_data"]
        self.batch_size = options["batch_size"]
        self.epochs = options["epochs"]
        self.save_path = options["save_path"]
        self.training_type = options["training_type"]
        self.num_classes = options.get("num_classes", 2)
        self.label_dict = options.get("label_dict", DEFAULT_LABEL_DICT)
        self.model_name = options.get("model_name", DEFAULT_MODEL_NAME)
        self.lr = options.get("lr", 2e-5)
        seed = options.get("seed", 42)
        torch.manual_seed(seed)
        np.random.seed(seed)
        transformer = DistillBERT(self.model_name, num_classes=self.num_classes)
        self.model, self.tokenizer = transformer.get_tokenizer_and_model()
        self.model.to(self.device)
        weights = options.get("class_weights")
        self.class_weights = (
            None
            if weights is None
            else torch.as_tensor(weights, dtype=torch.float, device=self.device)
        )

    def get_performance_metrics(self, preds, labels):
        return _classification_scores(preds, labels, self.num_classes)

    def set_training_parameters(self):
        if self.training_type not in TRAINING_LAYERS:
            raise ValueError("The training type is not valid")
        unfrozen_layers = TRAINING_LAYERS[self.training_type]
        classifier_params = [self.model.pre_classifier, self.model.classifier]

        if self.training_type == "all_training":
            for p in self.model.parameters():
                p.requires_grad = True
            return

        for p in self.model.parameters():
            p.requires_grad = False
        for module in classifier_params:
            for p in module.parameters():
                p.requires_grad = True
        for i in unfrozen_layers:
            for p in self.model.distilbert.transformer.layer[i].parameters():
                p.requires_grad = True

    def _step(self, input_ids, labels):
        mask = input_ids.ne(self.tokenizer.pad_token_id).long()
        outputs = self.model(input_ids, attention_mask=mask)
        loss = F.cross_entropy(outputs.logits, labels, weight=self.class_weights)
        return outputs.logits, loss

    def _epoch_scores(self, data_loader, optimizer=None):
        all_logits = []
        all_labels = []
        total_loss = 0.0
        for reviews, labels in tqdm(data_loader):
            input_ids = reviews.to(self.device)
            labels = labels.to(self.device)
            if optimizer is not None:
                self.model.zero_grad()
            logits, loss = self._step(input_ids, labels)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            all_logits.append(logits.detach().cpu().numpy())
            all_labels.append(labels.detach().cpu().numpy())
            total_loss += loss.item()
        precision, recall, f1 = self.get_performance_metrics(
            np.concatenate(all_logits),
            np.concatenate(all_labels),
        )
        return precision, recall, f1, total_loss / len(data_loader)

    def train(self, data_loader, optimizer):
        self.model.train()
        return self._epoch_scores(data_loader, optimizer)

    def eval(self, data_loader):
        self.model.eval()
        with torch.no_grad():
            return self._epoch_scores(data_loader)

    def execute(self):
        self.set_training_parameters()
        optimizer = AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=self.lr,
        )
        train_loader = DatasetLoader(
            self.train_data, self.tokenizer, label_dict=self.label_dict
        ).get_data_loaders(self.batch_size)
        val_loader = DatasetLoader(
            self.val_data, self.tokenizer, label_dict=self.label_dict
        ).get_data_loaders(self.batch_size, shuffle=False)

        os.makedirs(self.save_path, exist_ok=True)
        best_f1 = -1.0
        history = []
        for epoch in range(self.epochs):
            train_precision, train_recall, train_f1, train_loss = self.train(
                train_loader, optimizer
            )
            val_precision, val_recall, val_f1, val_loss = self.eval(val_loader)
            row = {
                "epoch": epoch + 1,
                "train_precision": train_precision,
                "train_recall": train_recall,
                "train_f1": train_f1,
                "train_loss": train_loss,
                "val_precision": val_precision,
                "val_recall": val_recall,
                "val_f1": val_f1,
                "val_loss": val_loss,
            }
            history.append(row)
            print(
                f"epoch {epoch + 1}/{self.epochs} "
                f"train_f1={train_f1:.4f} val_f1={val_f1:.4f}"
            )
            if val_f1 > best_f1:
                best_f1 = val_f1
                self.model.config.label2id = dict(self.label_dict)
                self.model.config.id2label = {index: label for label, index in self.label_dict.items()}
                self.model.save_pretrained(self.save_path)
                self.tokenizer.save_pretrained(self.save_path)
        return history


class Tester:
    def __init__(self, options: dict[str, Any]):
        self.save_path = options["save_path"]
        self.device = options["device"]
        self.test_data = options["test_data"]
        self.batch_size = options["batch_size"]
        self.num_classes = options.get("num_classes", 2)
        self.label_dict = options.get("label_dict", DEFAULT_LABEL_DICT)
        transformer = DistillBERT(self.save_path, num_classes=self.num_classes)
        self.model, self.tokenizer = transformer.get_tokenizer_and_model()
        self.model.to(self.device)

    def get_performance_metrics(self, preds, labels):
        return _classification_scores(preds, labels, self.num_classes)

    def test(self, data_loader):
        self.model.eval()
        total_recall = 0
        total_precision = 0
        total_f1 = 0
        total_loss = 0

        with torch.no_grad():
            for reviews, labels in tqdm(data_loader):
                input_ids = reviews.to(self.device)
                labels = labels.to(self.device)
                mask = input_ids.ne(self.tokenizer.pad_token_id).long()
                outputs = self.model(input_ids, attention_mask=mask, labels=labels)
                precision, recall, f1 = self.get_performance_metrics(
                    outputs.logits.cpu().numpy(),
                    labels.cpu().numpy(),
                )
                total_precision += precision
                total_recall += recall
                total_f1 += f1
                total_loss += outputs.loss.item()

        n = len(data_loader)
        return total_precision / n, total_recall / n, total_f1 / n, total_loss / n

    def execute(self):
        test_data_loader = DatasetLoader(
            self.test_data, self.tokenizer, label_dict=self.label_dict
        ).get_data_loaders(self.batch_size, shuffle=False)
        test_precision, test_recall, test_f1, test_loss = self.test(test_data_loader)
        print(
            f"test_loss: {test_loss:.4f} test_precision: {test_precision:.4f} "
            f"test_recall: {test_recall:.4f} test_f1: {test_f1:.4f}"
        )
        return test_precision, test_recall, test_f1, test_loss


def predict_label_ids(
    model,
    tokenizer,
    texts: list[str],
    device: torch.device,
    batch_size: int = 8,
) -> list[int]:
    """Argmax class ids for raw texts, using the homework padding mask."""
    model.eval()
    predicted: list[int] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = tokenizer(
                batch,
                add_special_tokens=True,
                truncation=True,
                max_length=512,
                padding=True,
                return_tensors="pt",
            )
            input_ids = encoded["input_ids"].to(device)
            mask = input_ids.ne(tokenizer.pad_token_id).long()
            logits = model(input_ids, attention_mask=mask).logits
            predicted.extend(int(x) for x in logits.argmax(dim=1).cpu().tolist())
    return predicted
