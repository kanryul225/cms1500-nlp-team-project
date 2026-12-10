"""Member A: local, fine-tuned BERT token classification with source offsets.

No hosted inference API is used. Member B owns all contextual interpretation.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

from .form_fields import FIELD_DEFINITIONS, SUPPORTED_CATEGORIES
from .schema import Evidence, Finding, Turn

MANUAL_CATEGORIES = frozenset(d.category for d in FIELD_DEFINITIONS if d.manual_only)
EXTRACTION_CATEGORIES = SUPPORTED_CATEGORIES - MANUAL_CATEGORIES


class ExtractionError(ValueError):
    """A local extraction failure, never substituted with demo findings."""


@dataclass(frozen=True)
class ExtractionConfig:
    model_path: str = "models/bert-ner"
    device: str = "auto"
    max_length: int = 512
    stride: int = 128

    def __post_init__(self):
        if not self.model_path.strip():
            raise ExtractionError("NLP_MODEL_PATH must name a local fine-tuned BERT checkpoint.")
        if self.device not in {"auto", "cpu", "cuda", "mps"}:
            raise ExtractionError("NLP_DEVICE must be auto, cpu, cuda, or mps.")
        if type(self.max_length) is not int or not 8 <= self.max_length <= 512:
            raise ExtractionError("NLP_MAX_LENGTH must be an integer between 8 and 512.")
        if type(self.stride) is not int or not 0 <= self.stride < self.max_length - 2:
            raise ExtractionError("NLP_STRIDE must be nonnegative and smaller than max_length - 2.")

    @classmethod
    def from_env(cls) -> ExtractionConfig:
        try:
            return cls(model_path=os.environ.get("NLP_MODEL_PATH", "models/bert-ner"),
                       device=os.environ.get("NLP_DEVICE", "auto"),
                       max_length=int(os.environ.get("NLP_MAX_LENGTH", "512")),
                       stride=int(os.environ.get("NLP_STRIDE", "128")))
        except ValueError as exc:
            if isinstance(exc, ExtractionError):
                raise
            raise ExtractionError("NLP_MAX_LENGTH and NLP_STRIDE must be integers.") from None


def check_turns(turns: list[Turn]) -> None:
    if not turns:
        raise ExtractionError("At least one source turn is required.")
    ids = set()
    for turn in turns:
        if not isinstance(turn, Turn) or not all(isinstance(x, str) and x.strip() for x in (turn.id, turn.speaker, turn.text)):
            raise ExtractionError("Each turn needs a nonempty ID, speaker, and text.")
        if turn.id in ids:
            raise ExtractionError("Source turn IDs must be unique.")
        ids.add(turn.id)


def check_labels(id2label: dict) -> list[str]:
    """Reject generic PER/ORG or randomly initialized LABEL_0 checkpoints."""
    try:
        pairs = {int(i): label for i, label in id2label.items()}
    except (ValueError, TypeError, AttributeError):
        raise ExtractionError("The checkpoint has no valid BIO label mapping.") from None
    if set(pairs) != set(range(len(pairs))):
        raise ExtractionError("Label IDs must be contiguous from zero.")
    labels = [pairs[i] for i in range(len(pairs))]
    if not labels or labels[0] != "O" or len(set(labels)) != len(labels):
        raise ExtractionError("The BIO vocabulary must start with O and contain unique labels.")
    for label in labels[1:]:
        if not isinstance(label, str) or label[:2] not in {"B-", "I-"} or label[2:] not in EXTRACTION_CATEGORIES:
            raise ExtractionError("Train with BIO labels matching the shared extraction categories.")
        counterpart = ("I-" if label.startswith("B-") else "B-") + label[2:]
        if counterpart not in labels:
            raise ExtractionError("Each category requires both B- and I- labels.")
    if len(labels) < 3:
        raise ExtractionError("The model must support at least one extraction category.")
    return labels


def decode_bio(text: str, predictions: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    """Decode original character offsets. Orphan I labels start a new entity."""
    spans = []
    active = None
    previous_end = 0
    for start, end, label in predictions:
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text) or start < previous_end:
            raise ExtractionError("Token offsets must be valid, ordered, and nonoverlapping.")
        previous_end = end
        if not isinstance(label, str) or (label != "O" and (label[:2] not in {"B-", "I-"} or label[2:] not in EXTRACTION_CATEGORIES)):
            raise ExtractionError("The model returned an unsupported BIO label.")
        if label == "O":
            if active:
                spans.append(tuple(active))
                active = None
            continue
        category = label[2:]
        # Never join across an unobserved nonwhitespace gap.
        continuation = active and label.startswith("I-") and active[2] == category and not text[active[1]:start].strip()
        if continuation:
            active[1] = end
        else:
            if active:
                spans.append(tuple(active))
            active = [start, end, category]
    if active:
        spans.append(tuple(active))
    return spans


def choose_device(torch, requested: str) -> str:
    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise ExtractionError("CUDA is not available; select cpu or auto.")
    if requested == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise ExtractionError("MPS is not available; select cpu or auto.")
    return requested


class BertNER:
    """Load only local trained weights; merge long-text overlapping windows."""
    def __init__(self, config: ExtractionConfig):
        path = Path(config.model_path)
        if not path.is_dir() or not (path / "config.json").is_file():
            raise ExtractionError("No local trained BERT checkpoint found. Run python -m scripts.train_ner --help, then set NLP_MODEL_PATH.")
        try:
            import torch
            from transformers import AutoConfig, AutoModelForTokenClassification, AutoTokenizer
        except ImportError:
            raise ExtractionError("Install PyTorch and Transformers with python -m pip install -r requirements.txt") from None
        try:
            model_config = AutoConfig.from_pretrained(str(path), local_files_only=True)
            if model_config.model_type != "bert" or not getattr(model_config, "claim_ner_trained", False):
                raise ExtractionError("Use a BERT NER checkpoint saved by the training script, not an untrained base model.")
            self.labels = check_labels(model_config.id2label)
            self.tokenizer = AutoTokenizer.from_pretrained(str(path), use_fast=True, local_files_only=True)
            if not self.tokenizer.is_fast:
                raise ExtractionError("A fast tokenizer is required for original source offsets.")
            self.model, info = AutoModelForTokenClassification.from_pretrained(str(path), local_files_only=True, output_loading_info=True)
            if info.get("missing_keys") or info.get("mismatched_keys"):
                raise ExtractionError("The checkpoint is incomplete; random weight initialization is not accepted.")
        except ExtractionError:
            raise
        except Exception:
            raise ExtractionError("Unable to load the local BERT/tokenizer files. Check the checkpoint and installed dependencies.") from None
        self.torch = torch
        self.device = choose_device(torch, config.device)
        self.model.to(self.device).eval()
        self.max_length = min(config.max_length, model_config.max_position_embeddings)
        if config.stride >= self.max_length - 2:
            raise ExtractionError("NLP_STRIDE is too large for this checkpoint's position limit.")
        self.stride = config.stride

    def predict(self, text: str) -> list[tuple[int, int, str]]:
        encoded = self.tokenizer(text, truncation=True, max_length=self.max_length,
                                 stride=self.stride, return_overflowing_tokens=True,
                                 return_offsets_mapping=True, padding=True, return_tensors="pt")
        offsets = encoded.pop("offset_mapping").tolist()
        encoded.pop("overflow_to_sample_mapping", None)
        sums = {}
        counts = {}
        with self.torch.inference_mode():
            for index in range(0, len(offsets), 8):
                batch = {k: v[index:index + 8].to(self.device) for k, v in encoded.items()}
                logits = self.model(**batch).logits.detach().cpu()
                for row, window in enumerate(offsets[index:index + 8]):
                    for token, (start, end) in enumerate(window):
                        if start == end:
                            continue
                        key = (start, end)
                        sums[key] = sums.get(key, self.torch.zeros(len(self.labels))) + logits[row, token]
                        counts[key] = counts.get(key, 0) + 1
        # Average predictions for the same source token instead of duplicating
        # entities from overlapping windows or truncating the end of a turn.
        return [(start, end, self.labels[int((sums[(start, end)] / counts[(start, end)]).argmax())])
                for start, end in sorted(sums)]


@lru_cache(maxsize=2)
def _load_backend(config: ExtractionConfig) -> BertNER:
    return BertNER(config)


def extract_admin_information(turns: list[Turn], *, config: ExtractionConfig | None = None,
                              backend: Any = None) -> list[Finding]:
    """Optional second NER head for admin spans; skip when no checkpoint is set."""
    path = os.environ.get("NLP_ADMIN_MODEL_PATH", "").strip()
    if backend is None and (not path or not Path(path).is_dir() or not (Path(path) / "config.json").is_file()):
        return []
    admin_config = config if config is not None else ExtractionConfig(model_path=path or "models/bert-admin-ner")
    extra = extract_information(turns, config=admin_config, backend=backend)
    return [replace(item, id=f"admin_{item.id}") for item in extra]


def extract_information(turns: list[Turn], *, config: ExtractionConfig | None = None,
                        backend: Any = None) -> list[Finding]:
    """Return source-grounded NER candidates, leaving B-owned labels as None.

    No normalization, code generation, subject inference, or row assignment
    happens here. The complete source turn is retained as contextual evidence.
    """
    check_turns(turns)
    config = config if config is not None else ExtractionConfig.from_env()
    backend = _load_backend(config) if backend is None else backend
    findings = []
    for turn in turns:
        try:
            predictions = backend.predict(turn.text)
            spans = decode_bio(turn.text, predictions)
        except ExtractionError:
            raise
        except Exception:
            raise ExtractionError("Local BERT inference failed; no partial results or demo fallback were returned.") from None
        for start, end, category in spans:
            findings.append(Finding(id=f"f{len(findings) + 1}", category=category,
                                    value=turn.text[start:end], evidence=[Evidence(turn.id, turn.text, start, end)]))
    return findings
