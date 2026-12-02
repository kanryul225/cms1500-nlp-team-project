"""Validated character-span annotations and BIO tokenization for BERT training."""
from __future__ import annotations

import json
from pathlib import Path

from .extraction import EXTRACTION_CATEGORIES, ExtractionError


def load_annotations(path: str) -> list[dict]:
    records = []
    ids = set()
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            if not isinstance(record, dict) or set(record) != {"id", "text", "entities"}:
                raise ValueError("Expected id, text, and entities.")
            if not isinstance(record["id"], str) or not record["id"].strip() or record["id"] in ids:
                raise ValueError("Record IDs must be nonempty and unique.")
            if not isinstance(record["text"], str) or not record["text"].strip() or not isinstance(record["entities"], list):
                raise ValueError("Each record requires text and an entities list.")
            entities = []
            for entity in record["entities"]:
                if not isinstance(entity, dict) or set(entity) != {"start", "end", "category"}:
                    raise ValueError("Entities require start, end, and category.")
                start, end, category = entity["start"], entity["end"], entity["category"]
                if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(record["text"]):
                    raise ValueError("Entity offsets must be valid half-open character ranges.")
                if not isinstance(category, str) or category not in EXTRACTION_CATEGORIES:
                    raise ValueError("Use a supported non-signature extraction category.")
                if record["text"][start:end] != record["text"][start:end].strip():
                    raise ValueError("Entity spans must not include surrounding whitespace.")
                entities.append(entity)
            entities.sort(key=lambda e: (e["start"], e["end"]))
            if any(left["end"] > right["start"] for left, right in zip(entities, entities[1:])):
                raise ValueError("Overlapping/nested spans are not supported by single-label BIO tagging.")
            record["entities"] = entities
        except (ValueError, TypeError, KeyError) as exc:
            raise ExtractionError(f"Annotation line {number}: {exc}") from None
        ids.add(record["id"])
        records.append(record)
    if not records:
        raise ExtractionError("The annotation file is empty.")
    return records


def make_labels(records: list[dict]) -> list[str]:
    categories = sorted({e["category"] for r in records for e in r["entities"]})
    if not categories:
        raise ExtractionError("Training data must contain at least one annotated entity category.")
    return ["O"] + [f"{prefix}-{category}" for category in categories for prefix in ("B", "I")]


def prepare_features(records, tokenizer, labels, max_length=512, stride=128):
    """Label all WordPieces; special/padding tokens use -100 in loss.

    Tokenization windows cover long records. An annotation cutting through a
    token is rejected rather than silently expanding or dropping the entity.
    """
    label2id = {label: i for i, label in enumerate(labels)}
    features = []
    for record in records:
        encoded = tokenizer(record["text"], truncation=True, max_length=max_length, stride=stride,
                            return_offsets_mapping=True, return_overflowing_tokens=True)
        all_offsets = {tuple(offset) for window in encoded["offset_mapping"] for offset in window if offset[0] != offset[1]}
        for entity in record["entities"]:
            if f"B-{entity['category']}" not in label2id:
                raise ExtractionError("Validation data contains a category missing from training labels.")
            contained = [(s, e) for s, e in all_offsets if entity["start"] <= s < e <= entity["end"]]
            if not contained or min(s for s, _ in contained) != entity["start"] or max(e for _, e in contained) != entity["end"]:
                raise ExtractionError("Annotation boundaries do not align with tokenizer offsets.")
        for window, offsets in enumerate(encoded["offset_mapping"]):
            targets = []
            for start, end in offsets:
                if start == end:
                    targets.append(-100)
                    continue
                label = "O"
                for entity in record["entities"]:
                    if start < entity["end"] and end > entity["start"]:
                        if start < entity["start"] or end > entity["end"]:
                            raise ExtractionError("An entity boundary cuts through a token.")
                        prefix = "B" if start == entity["start"] else "I"
                        label = f"{prefix}-{entity['category']}"
                        break
                targets.append(label2id[label])
            feature = {key: value[window] for key, value in encoded.items()
                       if key not in {"offset_mapping", "overflow_to_sample_mapping"}}
            feature["labels"] = targets
            features.append(feature)
    return features
