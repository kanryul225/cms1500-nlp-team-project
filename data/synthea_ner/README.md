# Synthea-derived NER training data

This is a template-generated **synthetic corpus for entity extraction**, rather than a collection of recorded doctor-patient conversations. Context-classifier training uses a separate mention dataset.

## Files and counts

| Split | Source patients | Full dialogues | Unique annotated utterances |
| --- | ---: | ---: | ---: |
| Training | 80 | 1,000 | 1,953 |
| Validation | 16 | 200 | 462 |
| Synthetic held-out test | 16 | 200 | 465 |

- `ner_train.jsonl`, `ner_validation.jsonl`, `ner_test.jsonl`: input files for the existing BERT training/evaluation functions. Each line contains exactly `id`, `text`, and `entities`.
- `conversations_*.jsonl`: complete dialogues, speaker roles, scenario, sentence-pattern IDs, source patient/encounter IDs, and links to the utterance records.
- `manifest.json`: archive SHA-256, source/citation, patient split, counts, generation seed, transformations, and limitations.
- `review_sample.json`: a small preview for reviewing generation quality. Do not use test examples to tune the model or generator.

A full dialogue contains several utterances. Identical utterances inside a split are included only once in its NER file. All statements from each source patient remain in one split. Patient IDs, complete sentence patterns, exact dialogue text, and exact utterance text do not overlap between splits. Related terminology can still overlap; this is intentional and does not make the corpus a real-world benchmark.

## What is labeled

13 categories: `patient_name`, `birth_date`, `sex`, `patient_address`, `patient_city`, `patient_state`, `patient_zip`, `service_date`, `diagnosis`, `procedure`, `facility_name`, `rendering_npi`, and `symptom`.

Offsets refer to the utterance text, use Python character indices, and exclude the end position. Labels describe mentions, including negated, uncertain, past, family, and planned mentions. They do not assert that every mentioned condition is an affirmed patient diagnosis. Full-form support in the application does not mean all form categories are represented in this dataset.

## Source and generation

Source: [Synthea downloads](https://synthetichealth.github.io/downloads.html), latest sample CSV archive. Although advertised as a 100-patient sample, the downloaded archive used here contains 112 eligible patients. See the manifest for its exact checksum.

Patient demographics, encounter dates, disorder-tagged conditions, performed procedures, facility names, and rendering-provider NPIs are joined by patient and encounter. Non-disease social/administrative findings are excluded from diagnosis selection. Source SNOMED codes remain metadata and are not mislabeled as ICD-10-CM or CPT codes.

The generator strips numeric suffixes from synthetic personal names and semantic tags such as `(disorder)` from displayed terms. These transformations are documented in the manifest.

`fact_origin=synthea_derived` means the utterance uses source facts. `fact_origin=scripted_augmentation` means symptoms or contexts were deliberately invented for training variety. In particular, absence, uncertainty, family history, historical events, and planned procedures are **not inferred from missing source records**. These scenarios are counterfactual additions and must not be described as original Synthea facts. Selected source-code metadata identifies the anchor encounter, not every augmented mention in the conversation.

Dataset files are produced by a deterministic Python generator using sentence templates and tracked span insertion. No generation model is called when the generator runs. Development of the generator and templates was assisted by OpenAI Codex, as disclosed in the project README. It includes positive/negative symptoms, family mentions, uncertainty, past and planned situations, repeated terms in different contexts, missing insurance information, and utterances without target entities.

## Training

From the project root, after installing `requirements.txt`:

```bash
python -m scripts.train_ner \
  --train data/synthea_ner/ner_train.jsonl \
  --validation data/synthea_ner/ner_validation.jsonl \
  --base-model google-bert/bert-base-uncased \
  --output models/bert-synthea \
  --epochs 3
```

The command downloads a base BERT model on first use, fine-tunes locally, and reports validation metrics. The saved evaluation results are linked from the project README. Keep test examples out of training and checkpoint selection; synthetic performance does not establish clinical reliability.

## Quality and limits

Automated checks verify the JSON contract, span bounds, label coverage, source joins, exact duplicate separation, and patient/template separation. These checks do **not** establish clinical realism or annotation quality. Human review remains necessary, especially for ambiguous terms and synthetic context scenarios. The corpus has limited source-patient and language diversity; 1,400 generated dialogues are not 1,400 independently collected visits. Held-out pattern scores measure synthetic generalization. Add independently written, reviewed conversations before making claims about real dialogue performance.

## Reproduce

Download the sample ZIP from the manifest's URL and verify its SHA-256 against `manifest.json`. Use the same archive and seed:

```bash
python -m scripts.build_synthea_ner \
  --source tmp/synthea/sample_csv.zip \
  --output data/synthea_ner_rebuilt \
  --seed 42
```

The output directory must be empty. The source ZIP stays outside Git in `tmp/`.

Source attribution: Walonoski et al. (2018), *Synthea: An approach, method, and software mechanism for generating synthetic patients and the synthetic electronic health care record*. [DOI: 10.1093/jamia/ocx079](https://doi.org/10.1093/jamia/ocx079). The Synthea downloads page permits unrestricted secondary use of its synthetic data; cite Synthea in the project report.
