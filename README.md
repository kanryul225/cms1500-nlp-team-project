# Conversation → Claim Draft

A **team project scaffold** for doctor–patient conversation → NLP extraction → editing CMS-1500 fields → PDF export. The field catalog covers all numbered form areas except reserved boxes. Member A uses local fine-tuned BERT NER; no hosted inference API is used. Member B's DistilBERT/rule context and lexical-support validation are integrated. Medical code retrieval and actual PDF generation remain unfinished.

## Getting started

Use Python 3.10 or later. Run these commands from the project directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Paste a transcript to run local A extraction, B context, validation, and full-form mapping. A trained local extraction checkpoint is required; production has no canned-data mode. Context defaults to local DistilBERT checkpoints when present, with a rule baseline otherwise. The diagnostic smoke script injects a clearly labeled fixture for wiring checks only.

Check the module connections without installing web dependencies or making API calls:

```bash
python3 -m scripts.smoke_demo
python3 -m unittest discover -s tests -v
```

## Implementation status

| Feature | Status |
| --- | --- |
| Transcript input and speaker splitting | Implemented |
| Production pipeline | Local model-only extraction; no demo fallback |
| Evidence quote checks | Implemented; semantic support checks still needed |
| Full field catalog, conservative mapping, missing-field display, web editing | Implemented |
| JSON download reflecting edited values | Implemented |
| Model extraction | Local BERT NER implemented; requires a fine-tuned checkpoint |
| Context resolution and support validation | Integrated: clinical DistilBERT/rules, schema roles, lexical support/conflicts |
| Validation | Combined schema/offset checks, lexical support and conflicts; complete billing validation remains pending |
| Actual CMS-1500 document preview and PDF download | TODO E; download button disabled |
| Medical code suggestions | TODO C; optional and not connected to the pipeline |
| Quantitative evaluation | A's Synthea NER data, frozen-checkpoint scores, and `scripts/evaluate_ner.py` are integrated; B context labels/training/test Macro-F1 checker implemented; field metrics pending |

The catalog includes 12 diagnosis slots and six service lines, with separate modifiers, amounts, identifiers, and date endpoints. Missing values stay blank, including Yes/No questions. Boxes 8, 9b, 9c, and 30 are reserved and excluded. Signature/authorization fields are represented but never populated from transcript findings. Official required-field checks, code-set verification, actual signing, and complete payer-specific claim validation are not implemented. A missing field is not automatically a required field.

## Repository layout

```text
app.py                      Web input, results, editing, and downloads
claim_app/
  schema.py                 Shared input/output contracts
  form_fields.py            Full field catalog and supported categories
  form_values.py            Conservative date/value normalization
  pipeline.py               Pipeline orchestration
  preprocess.py             Conversation turn splitting
  extraction.py             Local BERT loading, BIO decoding, source-grounded findings
  ner_data.py               Span annotation validation and BIO label alignment
  context.py                DistilBERT/rules with mention-local context
  context_data.py           B handwritten context examples
  distilbert.py             B classifier training/loading
  coding.py                 TODO C: code suggestions (optional)
  validation.py             Combined structure, source, offset, support and conflict checks
  mapping.py                Maps validated facts into the full field catalog
  pdf_export.py             TODO E: actual document generation
  demo.py                   Fixed sample for checking module connections
evaluation/
  metrics.py                TODO F: evaluation metrics
scripts/smoke_demo.py        Dependency-free sample pipeline
scripts/extract.py           Member A local extraction without Member B
scripts/train_ner.py         Fine-tune BERT and evaluate on validation data
scripts/evaluate_ner.py      Frozen A checkpoint scoring on held-out NER JSONL
scripts/build_synthea_ner.py Rebuild the Synthea template NER corpus
scripts/train_context.py     Fine-tune B DistilBERT heads on train/validation
scripts/check_context.py     Score B heads on a held-out split once
data/examples/              Small NER/context JSONL pilots
data/synthea_ner/           Member A Synthea-derived NER train/validation/test
output/extraction_eval/     Saved A validation and synthetic-test metrics
evaluation/extraction_metrics.py  Member A mention and evidence metrics
tests/test_contracts.py      Module contract checks
docs/TEAM_HANDOFF.md         Task allocation and acceptance criteria
requirements.txt            Web interface dependencies
```

## Integration contracts

```text
preprocess_transcript(text) → list[Turn]
extract_information(turns) → list[Finding]        # Implemented; configuration required
resolve_context(turns, findings) → list[Finding]  # Integrated clinical heads / rules
validate_extraction(turns, findings) → list[Issue]
map_to_form(findings, blocked_ids) → (list[Field], list[Issue])
Edit result.fields in the web interface
export_pdf(result.fields) → bytes                # TODO E
```

- `run_pipeline(text)` defaults to model mode and explicitly reports unimplemented functions. It never silently substitutes demo findings.
- The extractor converts BIO token labels and original character offsets into `Finding` objects. The fine-tuned model vocabulary must use the shared category names.
- Each `Finding` has a unique ID, source turn ID, and exact evidence quote. Findings with invalid evidence are blocked from automatic mapping. A matching quote alone does not prove that the extracted value is supported semantically.
- Automatic mapping requires assessed assertion, timing, and subject. Explicit historical dates may be relevant; planned or unresolved information requires review. Explicit negative answers can populate Yes/No fields. Symptoms and diagnosis descriptions are not inserted into code fields.
- `PipelineResult.fields` is the single source of truth for form values. The PDF exporter receives **the fields edited in the web interface** rather than rerunning extraction or reading the original model response.
- Use `""` for empty field values, omit findings for missing facts, and use `None` for unassessed context. Do not invent confidence values that resemble calibrated probabilities.
- Keep code suggestions separate as `CodeCandidate` objects. They are not automatically accepted or inserted into form fields.
- Agree with the team before changing `schema.py` or function signatures. Owners can independently implement their models and function bodies.

See [docs/TEAM_HANDOFF.md](docs/TEAM_HANDOFF.md) for task assignments and acceptance criteria.

## Full-form extraction contract

Use `claim_app.form_fields.SUPPORTED_CATEGORIES` as the category vocabulary. It combines form categories with the intermediate `symptom`, `diagnosis`, and `procedure` categories. `Category` is now a string alias; `validate_extraction()` checks membership at runtime. `FIELD_DEFINITIONS` contains immutable definitions with keys, box numbers, sections, normalization kinds, subject rules, and manual-only flags.

There are two new optional attributes on `Finding`:

- `service_line`: integer 1–6, required when mapping service-row categories.
- `diagnosis_slot`: letter A–L, required when mapping `diagnosis_code`.

Use semantic categories such as `charge` or `diagnosis_code`, not output keys such as `charge_2`. Output keys preserve the original key for the first row/slot; later keys use suffixes (`charge_2`, `diagnosis_code_b`). Row/slot associations must come from documented grouping and explicit extraction logic. The mapper never assigns missing associations itself.

```python
Finding(
    id="f1", category="charge", value="75.00",
    evidence=[Evidence(turn_id="t3", quote="The charge was 75.00.")],
    assertion="affirmed", timing="current", subject="patient",
    service_line=2,
)
```

Subjects now include `insured`, `other_insured`, `provider`, `facility`, and `insurer`, in addition to `patient`, `family`, `other`, and `unknown`. For example, `insured_name` requires subject `insured`; `provider_npi` requires subject `provider`. Field definitions list the allowed subjects. Member B must account for these labels.

Uncertain, conflicting, wrong-subject, or invalid-format values remain blank and produce review issues. Fields with such issues use `review_required`; absent fields use `missing`. Findings with missing row/slot associations produce an issue identifying the finding. Clinical intermediate findings remain available for review even if they have no direct form field.

Billing codes must be explicitly present in their cited evidence, not generated from clinical descriptions. This is only an evidence/shape check, not authoritative code validation. Dates normalize to ISO only when an unambiguous complete date is supplied. Totals, codes, demographics, and negative answers are never inferred by the mapper. Manual edits remain outside extraction validation and must be reviewed separately.

The full catalog follows the [NUCC 02/12 form reference](https://www.nucc.org/images/stories/PDF/1500_claim_form_instruction_manual_2025_07-v13.pdf). The existing website remains a generic editor, not the actual form layout. Context assessment is integrated; PDF export is still a TODO.

## Run Member A: local BERT NER

The starting checkpoint for training is `google-bert/bert-base-uncased`. Fine-tune it for token classification using character-span annotations. This follows the [Hugging Face token-classification workflow](https://huggingface.co/docs/transformers/tasks/token_classification). No OpenAI dependency, API key, prompting, or remote inference service is used.

### 1. Prepare annotations

Each JSONL line describes one source utterance. Offsets are zero-based Python character positions; `end` is exclusive.

```json
{"id":"sample_1","text":"I have a cough.","entities":[{"start":9,"end":14,"category":"symptom"}]}
```

Use categories from `claim_app.extraction.EXTRACTION_CATEGORIES`. Preserve negated, uncertain, historical, planned, and family mentions. Annotate the entity span itself; B receives the whole source turn and judges its context. Overlapping/nested spans are rejected because the current model assigns one BIO label per token.

`data/examples/ner_train.jsonl` and `ner_validation.jsonl` contain only six/two synthetic examples in four categories. They demonstrate file format and execution, not adequate training data.

Member A's development corpus is in `data/synthea_ner/`: 1,953 / 462 / 465 unique annotated utterances for train / validation / synthetic held-out test, covering 13 categories. It is template-derived from Synthea plus scripted context examples, not recorded clinical dialogue. See [data/synthea_ner/README.md](data/synthea_ner/README.md). Fine-tuned weights belong in `models/bert-synthea/` and are not committed.

### 2. Fine-tune BERT

Install `requirements.txt`, then run:

```bash
python -m scripts.train_ner \
  --train data/synthea_ner/ner_train.jsonl \
  --validation data/synthea_ner/ner_validation.jsonl \
  --base-model google-bert/bert-base-uncased \
  --output models/bert-synthea \
  --epochs 3
```

The tiny `data/examples` JSONL files remain available to check the training command. A production checkpoint should use `data/synthea_ner`.

The first training run downloads pretrained weights/tokenizer from Hugging Face. Training and subsequent inference execute locally. `--device auto` selects CUDA, Apple MPS, or CPU; use `--device cpu` if needed. Existing output directories must be empty. `models/` is ignored by Git.

The training script validates spans, rejects train/validation overlap, aligns BIO labels to WordPiece offsets, masks special/padding tokens, trains a token-classification head, and saves weights/tokenizer plus `training_results.json`. Validation reports extraction precision/recall/F1; it is not the final untouched test set. Only categories present in training receive output labels. Full form coverage does not mean the model has learned every field category.

A baseline experiment can compare standard BERT with a biomedical BERT checkpoint using identical annotations and splits. Both must be fine-tuned; this replaces the former zero-shot/few-shot plan.

### 3. Extract with trained local weights

```bash
mkdir -p tmp/experiments
python -m scripts.extract \
  --input path/to/transcript.txt \
  --model-path models/bert-synthea \
  --output tmp/experiments/findings.json
```

`.env.example` sets `NLP_MODEL_PATH=models/bert-synthea`. The checkpoint is about 415 MiB and is gitignored under `models/`. Optional settings are in `.env.example`; `.env` is not loaded automatically. Use `--input -` for stdin. No model download or inference request is made by the extractor: it requires local files. A missing, untrained, incorrectly labeled, or incomplete checkpoint fails explicitly instead of returning random-head predictions or demo results.

Score a frozen A checkpoint without calling Member B:

```bash
python -m scripts.evaluate_ner \
  --model-path models/bert-synthea \
  --data data/synthea_ner/ner_test.jsonl \
  --output-dir tmp/evaluation/bert-synthea-test
```

Saved Member A metrics are in `output/extraction_eval/` (synthetic-test F1 0.9253 on this template corpus; not clinical accuracy).

Long utterances are tokenized into overlapping windows, with logits averaged for repeated source tokens before BIO decoding. Values are sliced from original text, preserving case and punctuation. The complete source turn is retained as evidence, including negation and attribution. Repeated mentions remain separate. No codes, totals, dates, row/slot assignments, or demographic values are invented. Evidence also carries optional source character offsets (`start`, `end`, end exclusive), allowing B to identify repeated mentions in the same turn. A leaves `assertion`, `timing`, and `subject` as `None`; the integrated pipeline fills them in B.

Use `evaluation.extraction_metrics.evaluate_extraction(predicted, expected)` for normalized mention precision/recall/F1. It matches category, value, source turn IDs, and associations; IDs and B's context labels are ignored. The additional quote metrics require matching normalized evidence text. For BERT annotations, reference evidence should use the complete source turn, as inference does.

Tests include real local tiny BERT training, saving/reloading, subword alignment, and long-window inference. Tiny test models start with random weights and verify software mechanics only. They are temporary and are not the project NER checkpoint. The Synthea-trained checkpoint lives at `models/bert-synthea/`. Those scores are not real clinical-dialogue accuracy.

## Integrated A + B pipeline

```bash
# Rule-only B evaluation; works without trained A/B checkpoints.
CLAIM_CONTEXT_BACKEND=rules python3 -m scripts.evaluate_nlp

# A real run needs models/bert-synthea. B can initially use its rule baseline.
CLAIM_CONTEXT_BACKEND=rules streamlit run app.py

# Train B clinical heads on train/validation only (downloads a base model).
python3 -m scripts.train_context --training-type all_training --epochs 12

# Score the untouched test split once; writes output/context_eval/test_results.json
python3 -m scripts.check_context --split test
```

B settings: `CLAIM_CONTEXT_BACKEND=auto|rules|distilbert` and `CLAIM_CONTEXT_CHECKPOINT_DIR=checkpoints/context`. Missing A weights are an explicit error. `auto` permits the documented B rule fallback when checkpoints/dependencies are absent; `distilbert` requires checkpoints. The evaluation script reports absent A weights as `test_extraction: null`, with a note that context scores use supplied gold candidates.

Integration decisions:

- A's complete 205-field catalog and B's model-only production pipeline are preserved.
- B's clinical DistilBERT heads keep their original label order. Expanded administrative categories use schema-aware rules; old heads are not resized or treated as trained for new subject labels.
- Entity offsets locate each occurrence before clause-level context is selected. Negation/family cues in another clause no longer automatically contaminate the target mention. Repeated legacy values without offsets or a specific quote abstain. These are heuristic scope rules, not a complete clinical language interpreter.
- B's lexical value-support and assertion conflict checks coexist with A's category, row/slot, source, and offset checks. Support must come from cited evidence, not unrelated unquoted text. Different times/service associations are separated during conflict checks.
- A's metric import forwards to B's shared metric implementation to prevent divergent scoring rules. Per-label context reports include all shared subject labels.
- Original A/B branches are preserved; the integration is proposed through a separate PR.

B's handwritten context examples in `data/examples/context_{train,validation,test}.jsonl` are a pilot, not a representative end-to-end extraction dataset. Training uses `train`, checkpoint selection uses `validation`, and `scripts.check_context` reports Macro-F1 on `test` once. Mentions from the same conversation stay in one split. First project targets are Macro-F1 0.80 for assertion, timing, and subject;

## Team collaboration

Clone the private repository after accepting the collaborator invitation:

```bash
git clone https://github.com/kanryul225/cms1500-nlp-team-project.git
cd cms1500-nlp-team-project
```

Use `feature/extraction` for Member A and `feature/context-validation` for Member B. Both branches start from the initial scaffold. Agree before changing `schema.py`.

```bash
git fetch origin
git switch --track origin/feature/extraction
# Implement and test your assigned functions.
git add claim_app/extraction.py
git commit -m "Implement candidate extraction"
git push
```

Member B should switch to `origin/feature/context-validation` instead. Open a pull request into `main` and ask the other member to review it. Pull the latest `main` before starting new work. Do not commit model weights, credentials, or identifiable patient data.

The one-page overview is in `output/pdf/team_project_structure_and_nlp_plan.pdf`. Complete and evaluate the NLP pipeline before expanding the web interface and PDF features.
