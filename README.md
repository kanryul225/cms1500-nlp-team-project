# Conversation to CMS-1500

**CSE 354 NLP Application Project**

A local NLP application that converts doctor-patient conversations into partial CMS-1500 claim drafts. BERT extracts mentions, three DistilBERT classifiers assess their context, and validation rules determine which values can populate the form. Users can inspect the evidence, edit the draft, and download a PDF.

The application supports **205 editable fields**. The primary BERT extractor uses **13 clinical/identity categories**. An optional second token classifier at `models/bert-admin-ner` adds insurance, identifier, phone, referring-provider, work/hospitalization dates, and spoken billing-code spans. If that checkpoint is absent, those fields stay blank. Evaluation uses synthetic data. PDF export fills the first page of the bundled `assets/form-cms1500-2.pdf` template.

[Installation](#installation) · [Demo](#demo) · [Training](#training) · [Evaluation](#evaluation) · [Human-confirmed suggestions](#human-confirmed-suggestions) · [Implementation](#implementation) · [Sources](#sources-and-reused-code)

## Pipeline

```text
Conversation → Speaker turns → BERT entity extraction (+ optional admin NER)
             → Source span repair → DistilBERT context classification
             → Validation and field mapping → Editable draft → PDF preview and download
```

Each extracted mention retains its source quote and character offsets. Context classification assigns assertion, timing, and subject labels. Conflicting, unsupported, or inappropriate candidates are flagged for review. Diagnosis descriptions may produce code candidates in the suggestion interface, but candidates require explicit user confirmation. Signatures are never inferred from conversation text.

## Installation

Use **Python 3.10 or 3.11**. CUDA, Apple MPS, and CPU are supported for extraction; CPU is sufficient to run the application. Context training and the standalone context evaluator use CUDA when available and CPU otherwise.

```bash
git clone --branch integration/nlp https://github.com/kanryul225/cms1500-nlp-team-project.git
cd cms1500-nlp-team-project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`.

Main dependencies include PyTorch, Transformers, Tokenizers, scikit-learn, Streamlit, and PyMuPDF. Versions and platform-specific constraints are in [requirements.txt](requirements.txt).

### Trained checkpoints

The full application uses five checkpoints: two BERT extractors and three DistilBERT context classifiers. The original BERT extractor is also included for the reported comparison:

```text
models/bert-robust-v2/          Primary BERT extractor (13 categories)
models/bert-admin-ner/          Administrative BERT extractor (26 categories)
models/bert-synthea/            Original BERT extractor for comparison
checkpoints/context/
  assertion/                  DistilBERT assertion classifier
  timing/                     DistilBERT timing classifier
  subject/                    DistilBERT subject classifier
  training_summary.json       Label metadata for legacy checkpoints
```

Retain the weights, model configuration, tokenizer files, and context training summary when transferring checkpoints. The original `models/bert-synthea/` checkpoint is additionally required to reproduce the old/new comparison.

**[Download all trained checkpoints from Google Drive](https://drive.google.com/file/d/1KBfkcim7U2pznqTdQPVM4b-ObFTiHutR/view?usp=sharing)** — `cms1500-models-v2.zip`, approximately 1.83 GiB.

The archive includes all six saved models: the primary extractor, administrative extractor, original comparison extractor, and three context classifiers.

1. Download and extract `cms1500-models-v2.zip`.
2. Open the extracted `cms1500-models` folder.
3. Copy its `models` and `checkpoints` folders into the project root, alongside `app.py`. Merge existing folders if prompted; do not place the outer `cms1500-models` folder inside `models`.
4. Keep all tokenizer, configuration, weight, and metadata files together. The included `README.txt` provides installation instructions, and `SHA256SUMS.json` records checkpoint checksums.

After copying, the paths should match the structure above. No further training is required to use the supplied checkpoints. The web application automatically uses the installed administrative extractor; if that checkpoint is omitted, the optional administrative stage is skipped. Weights are distributed through Drive rather than Git; the training commands below are provided for reproduction.

Paths and backend settings can be overridden using the environment variables in [.env.example](.env.example). This file documents the settings; `.env` files are not loaded automatically. The web application defaults to `bert-robust-v2` and requires learned context checkpoints. For standalone pipeline commands, set `NLP_ADMIN_MODEL_PATH=models/bert-admin-ner` to enable the administrative extractor; the web app sets this default automatically.

## Demo

After installing the checkpoints:

```bash
streamlit run app.py --server.address 127.0.0.1 --server.port 8502
```

Open **http://127.0.0.1:8502**.

1. Choose a conversation under **Example conversations**, or paste a conversation with `Doctor:` and `Patient:` speaker labels.
2. Select **Fill in my form** and inspect the suggested values.
3. Use **Change section** to navigate. Pink fields are empty, not necessarily required.
4. Correct values and select **Save changes** before switching sections.
5. Review **Suggested entries** and add confirmed values with **Add to form** or **Add all suggestions**.
6. Review flagged information under **Check these details**.
7. Open **Preview and download** and select **Download PDF**.

The workspace has **Edit your form**, **Suggested entries**, **Check these details**, and **Preview and download**. A red dot appears on **Suggested entries** and matching form fields when suggestions are waiting. Delete a suggestion to remove it from the current draft. Suggestions dependent on other suggestions are shown for review before **Add all suggestions**; add their related entries first to accept them individually. Accepted suggestions use the same manual-edit path as typed corrections; nothing is written to the form automatically.

Example 2 is an office immunization that includes insurance type, insured date of birth and sex (Boxes 1 and 11a), plus spoken procedure and diagnosis codes so Boxes 24D and 24E can be suggested. Example 3 is a hospital stay with dates unable to work, a referring provider, and hospitalization dates (Boxes 16–18). Example 4 is a Medicare auto-accident urgent care visit covering Box 10 accident details, payer versus patient addresses, an ordering provider (Box 17 qualifier DK), facility and rendering NPI phrasing, crutches/ankle-sprain codes, and place-of-service 20.

The conversation remains visible after processing. Changing it requires generating a new draft; saved edits are reflected in the PDF. Longer scripted examples are in [data/regressions](data/regressions).

For a command-line run using the same processing pipeline:

```bash
NLP_ADMIN_MODEL_PATH=models/bert-admin-ner python -m scripts.check_pipeline \
  --input data/regressions/maria_mixed_conversation.txt \
  --model-path models/bert-robust-v2 \
  --context-dir checkpoints/context \
  --context-backend distilbert \
  --output output/runs/learned_pipeline.json
```

Use `--context-backend rules` with a different output path for the rule-based context baseline. The baseline still requires a trained BERT extractor. For a dependency-free fixture check without model weights, run `python -m scripts.smoke_demo`; its fixed findings are for software checks, not model evaluation.

## Data

| Dataset | Train | Validation | Test | Purpose |
| --- | ---: | ---: | ---: | --- |
| Synthea-derived utterances | 1,953 | 462 | 465 | Original extraction training |
| Reinforced extraction corpus | 5,447 | 939 | 478 | Continued extraction training |
| Combined admin-span corpus | 1,386 | 235 | 120 + 116 | Second NER head (insurance, IDs, phones, codes, dates) |
| Context mentions | 145 | 38 | 47 | Assertion, timing, and subject classification |
| Authored challenge | — | — | 38 | Additional extraction diagnostics |

The reinforced train and validation splits include the corresponding original records; its 478 test utterances form a separate set. The admin combined train/validation concatenates original slot-frame records with conversational records; both admin tests stay held out. Counts are utterances or mentions, not independent clinical visits.

- [Original extraction data](data/synthea_ner/)
- [Reinforced extraction data](data/robust_ner_v2/)
- [Conversational admin NER](data/admin_ner/), [original admin NER](data/admin_ner_original/), [combined admin NER](data/bert-admin-ner/)
- [Context train](data/examples/context_train.jsonl), [validation](data/examples/context_validation.jsonl), and [test](data/examples/context_test.jsonl)
- [Authored challenge](data/regressions/ner_challenge_v2.jsonl)

NER records contain `id`, `text`, and `entities`; each entity has a category and zero-based, end-exclusive character offsets. The 13 categories are patient name, birth date, sex, street address, city, state, ZIP, service date, diagnosis, procedure, facility name, rendering NPI, and symptom.

Synthea supplies synthetic source facts; Python templates add language and scripted contexts. These are not recorded conversations. Phone numbers, insurance IDs, and spoken billing codes are labeled only by the optional admin NER head, not by the 13-label model.

## Training

Run commands from the repository root. Training may download pretrained models from Hugging Face; saved-model inference runs locally. Use new output directories to preserve supplied checkpoints. All BERT token classifiers (original, reinforced, and admin) use **3 epochs**. The DistilBERT context classifiers use **12 epochs**.

### Original BERT extractor

```bash
python -m scripts.train_ner \
  --train data/synthea_ner/ner_train.jsonl \
  --validation data/synthea_ner/ner_validation.jsonl \
  --base-model google-bert/bert-base-uncased \
  --output models/bert-synthea \
  --epochs 3 --batch-size 4 --learning-rate 3e-5 --device auto
```

### Reinforced BERT extractor

This continues from the original fine-tuned model with the same BIO label vocabulary.

```bash
python -m scripts.train_ner \
  --train data/robust_ner_v2/ner_train.jsonl \
  --validation data/robust_ner_v2/ner_validation.jsonl \
  --base-model models/bert-synthea \
  --output models/bert-robust-v2 \
  --epochs 3 --batch-size 8 --learning-rate 1e-5 --device auto
```

Both commands default to seed 42, maximum length 512, and overlapping-window stride 128. The current trainer selects the epoch with minimum validation loss. BERT-robust-v2 selected epoch 1. Retraining can vary by hardware and software versions and need not reproduce historical weights exactly.

### DistilBERT context classifiers

```bash
python -m scripts.train_context \
  --training-type all_training --task all \
  --epochs 12 --batch-size 8 --lr 2e-5 --seed 42 \
  --save-dir checkpoints/context
```

All three classifiers use class-weighted loss and select checkpoints on validation Macro-F1. The rule-based context baseline requires no training.

### Admin-span BERT extractor

This is a second token classifier. It does not replace `models/bert-robust-v2`. Train it from `google-bert/bert-base-uncased` (or continue from robust-v2 with `--expand-labels`) on the **combined** original + conversational splits. Always write the checkpoint to `models/bert-admin-ner`. The trainer will not overwrite an existing directory; move or delete a previous `models/bert-admin-ner` first.

```bash
python -m scripts.build_admin_ner --output data/admin_ner
python -m scripts.build_admin_ner --combine-original data/admin_ner_original --combine-conversational data/admin_ner --output data/bert-admin-ner
python -m scripts.train_ner --train data/bert-admin-ner/ner_train.jsonl --validation data/bert-admin-ner/ner_validation.jsonl --output models/bert-admin-ner --epochs 3 --batch-size 4 --learning-rate 3e-5 --device auto
```

Then set `NLP_ADMIN_MODEL_PATH=models/bert-admin-ner`. If that path has no `config.json`, `extract_admin_information` is a no-op and the 13-label pipeline still runs.

## Evaluation

Evaluate a frozen extractor without context classification or form mapping:

```bash
python -m scripts.evaluate_ner \
  --model-path models/bert-robust-v2 \
  --data data/robust_ner_v2/ner_test.jsonl \
  --output-dir output/runs/robust-v2-test
```

To evaluate the original extractor, substitute `models/bert-synthea` and `data/synthea_ner/ner_test.jsonl`. To compare both saved checkpoints across all three evaluation sets:

```bash
python -m scripts.compare_ner_models \
  --old models/bert-synthea --new models/bert-robust-v2 \
  --output output/runs/extraction-comparison.json
```

Score the admin head on the two held-out admin tests (not used in training or model selection):

```bash
python -m scripts.evaluate_ner \
  --model-path models/bert-admin-ner \
  --data data/bert-admin-ner/ner_test_original.jsonl \
  --output-dir output/runs/admin-original-test

python -m scripts.evaluate_ner \
  --model-path models/bert-admin-ner \
  --data data/bert-admin-ner/ner_test.jsonl \
  --output-dir output/runs/admin-conversational-test
```

Evaluate context classifiers on gold mentions, or run the rule-based baseline:

```bash
python -m scripts.check_context \
  --split test --checkpoint-dir checkpoints/context \
  --output-dir output/runs/context

CLAIM_CONTEXT_BACKEND=rules python -m scripts.evaluate_nlp
```

The rule evaluator's context scores use supplied gold mentions; its extraction result is omitted when no configured extraction checkpoint is present. These are separate from end-to-end field accuracy.

Use fresh extraction/comparison output paths. Keep test sets out of training and model selection. Regression scenarios and explanatory probes are diagnostics, not independent accuracy benchmarks.

### Recorded results

| Extraction evaluation | Original F1 | Reinforced F1 |
| --- | ---: | ---: |
| Original synthetic test, 465 utterances | 0.9253 | 0.9501 |
| New synthetic test, 478 utterances | 0.4130 | 0.9734 |
| Authored challenge, 38 utterances | 0.5000 | 0.8142 |

Administrative extractor results are reported separately because this model uses different categories and data from the primary extractor.

| Administrative extraction split | Utterances | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Validation | 235 | 0.8242 | 0.8841 | 0.8531 |
| Conversational test | 120 | 0.6445 | 0.7434 | 0.6904 |

[Administrative test results](output/evaluation/admin-ner-test.json) include per-category scores and checkpoint/data checksums. Validation and test scores are distinct; the original 116-utterance administrative test is a separate evaluation set.

| Context task, 47 test mentions | Macro-F1 |
| --- | ---: |
| Assertion | 0.8693 |
| Timing | 0.8520 |
| Subject | 0.9058 |

[Extraction comparison](output/evaluation/robust-v2-comparison.json) · [Context test results](output/context_eval/test_results.json) · [Context validation results](output/context_eval/validation_results.json)

Extraction metrics match category, normalized value, source turn, and optional row/slot associations. They are computed before context, span repair, and mapping. Context metrics use gold mentions. Neither table establishes clinical accuracy or end-to-end form accuracy.

Administrative integration also tracks explicitly named patient/relative/insured roles, abstains on unresolved possessive pronouns, excludes explicitly rejected dates, and prevents invalid numeric candidates from blocking a valid supported field. This is separate from the raw extraction comparison above.

## Human-confirmed suggestions

The web workspace has a **Suggested entries** tab. Suggestions are computed by `claim_app/suggestions.py` from the current draft and conversation; nothing is ever written to the form automatically. An accepted suggestion is applied through the manual-edit path (`editor.apply_edits`), so it is validated, recorded as a user entry, and stays outside extraction validation, matching the existing manual-edit policy. Three sources are used:

1. **Deterministic rules.** ICD indicator `0` once diagnoses exist, Box 14 qualifier `431` when an illness date is set, one unit for active service lines, relationship `Self` when the insured name matches the patient name, EIN/SSN from the Box 25 number format, and diagnosis pointers at filled slots.
2. **Conversation patterns.** Insurer/insured identifiers, names, addresses, city/state/ZIP, telephone, plan name, insured sex, referring provider, work/hospitalization dates, and spoken billing codes when the admin NER head labeled them; Box 10 employment/auto/other accident answers, including an auto-accident state; place-of-service keywords for active service lines; the Box 24C emergency indicator when an emergency visit is described; and extracted service dates (Box 24A) that the mapper refused to place because no service row was identified. Values are shown with the original wording for confirmation. The same diagnosis code is not re-suggested into every empty Box 21 slot.
3. **Local code retrieval.** Lexical candidate lookup over small local catalogs in `data/code_catalogs/` for affirmed, patient-subject, current/historical diagnosis and symptom findings (ICD-10-CM, Box 21) and procedure findings (HCPCS Level II, Box 24D). Candidate lists are also recorded as `CodeCandidate` entries in the exported JSON. ICD-10-CM and HCPCS Level II are public; CPT is AMA-licensed and deliberately not shipped, so many procedures correctly produce no candidates. A complete CMS ICD-10-CM release file can be dropped into `data/code_catalogs/`.

Negated, non-patient, planned, or unclear findings never produce code suggestions. Candidates come from demo subsets and are not authoritative coding; a certified coder must confirm every code before any real use.

### Tests and diagnostics

```bash
python -m unittest discover -s tests -q
NLP_MODEL_PATH=models/bert-robust-v2 CLAIM_CONTEXT_BACKEND=distilbert python -m scripts.audit_pipeline
python -m scripts.analyze_extraction --output output/runs/controlled-probes.json
```

The latest local verification passed 168 tests, including checks using the installed administrative checkpoint. The unit and application tests cover contracts, token alignment, long-window inference, normalization, editing, field navigation, and PDF export. Tiny temporary BERT models test training mechanics. `audit_pipeline` and `analyze_extraction` additionally require the project checkpoints.

The [recorded controlled probes](output/analysis/report_controlled_probes.json) and [turn-length diagnostic](output/audit/ner_diagnosis_v2.json) support the report's error analysis. [Integrated scripted outputs](output/audit/robust-v2-integrated-regressions.json) retain the corresponding evidence and review issues.

## Implementation

The following files contain the main project implementations and adaptations. The DistilBERT training structure was adapted from CSE 354 Assignment 2; its provenance is retained in the source.

| File | Main functions or classes | Project work |
| --- | --- | --- |
| `app.py` | `section_for`, `choose_section`, `plain_reason`, form handlers | Conversation entry, review, editing, and downloads |
| `claim_app/preprocess.py` | `preprocess_transcript` | Speaker-turn segmentation |
| `claim_app/extraction.py` | `BertNER`, `decode_bio`, `extract_information`, `extract_admin_information` | Local BIO extraction plus optional admin NER head |
| `claim_app/ner_data.py` | `load_annotations`, `prepare_features` | Span validation and token-label alignment |
| `claim_app/context.py` | `resolve_context`, `_mention_text`, `_resolve_with_distilbert`, `_resolve_with_rules` | Mention-local clinical context and rule baseline |
| `claim_app/distilbert.py` | `DistillBERT`, `DatasetLoader`, `Trainer`, `predict_label_ids` | Adapted training, checkpoint loading, and label prediction |
| `claim_app/person_context.py` | `explicit_bindings`, `administrative_subject`, `explicitly_rejected` | Administrative attribution and correction cues |
| `claim_app/span_repair.py` | `repair_source_spans` | Source-bound date and span repair |
| `claim_app/validation.py` | `validate_extraction`, `_value_supported`, `_conflicting_assertions` | Evidence, value-support, and conflict checks |
| `claim_app/mapping.py` | `map_to_form` | Conservative mapping into the field catalog |
| `claim_app/editor.py` | `normalize_field`, `apply_edits`, `draft_issues` | Transactional manual edits and consistency checks |
| `claim_app/pdf_export.py` | `export_pdf`, `render_preview` | Fillable CMS-1500 template, fit checks, and preview |
| `claim_app/suggestions.py` | suggestion builders | Human-confirmed form suggestions and local code retrieval |
| `claim_app/code_catalog.py` | lexical code lookup | Demo ICD-10-CM and HCPCS candidate retrieval |
| `claim_app/pipeline.py` | `run_pipeline` | Processing orchestration |
| `scripts/` | Training, generation, scoring, and diagnostic entry points | Reproduction commands listed above |
| `evaluation/` | Extraction, context, and unsupported-candidate metrics | Automatic scoring |

`claim_app/schema.py` and `form_fields.py` define shared contracts and field requirements. `data/` contains annotations and provenance, `tests/` contains automated checks, and `output/` retains selected evaluation evidence. Local model weights, experiment logs, generated exports, and superseded planning documents are excluded from the submission tree.

## Sources and reused code

- **Course code:** the sequence-classification structure in `claim_app/distilbert.py` is adapted from the team's CSE 354 Assignment 2 notebook, `NLP_HW2.ipynb`. The course notebook is not redistributed here; no public source URL is available in this repository.
- **BERT:** [google-bert/bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased), fine-tuned using [Transformers token classification](https://huggingface.co/docs/transformers/tasks/token_classification).
- **DistilBERT:** [distilbert/distilbert-base-uncased](https://huggingface.co/distilbert/distilbert-base-uncased), fine-tuned for the three context tasks.
- **Synthetic patient data:** [Synthea downloads](https://synthetichealth.github.io/downloads.html). Dataset manifests retain the source archive URL, checksum, and transformations. Reference: Walonoski et al. (2018), [doi:10.1093/jamia/ocx079](https://doi.org/10.1093/jamia/ocx079).
- **Form template:** bundled fillable CMS-1500 at [assets/form-cms1500-2.pdf](assets/form-cms1500-2.pdf).
- **Field reference:** [NUCC 1500 instruction manual](https://www.nucc.org/images/stories/PDF/1500_claim_form_instruction_manual_2025_07-v13.pdf).

Application orchestration, dataset generators, validation and mapping rules, the editor, and PDF integration were developed in this repository rather than imported as a complete external application. External packages, pretrained weights, and source data retain their respective terms.

## Limitations

Evaluation is synthetic and the context test set is small. Numeric distractors, unfamiliar clinical terms, corrections across turns, and service-row associations remain challenging. The application does not automatically accept suggested billing codes, populate signatures from dialogue, verify payer-specific requirements, or submit claims. PDFs are English/ASCII review drafts on the bundled fillable CMS-1500 template, not submission-ready claims.
