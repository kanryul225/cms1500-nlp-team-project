# Project Structure and Two-Person Development Plan

## Current integration status

A's BERT extraction and B's DistilBERT/rule context and lexical validation are combined on `integration/nlp`. The README is the current execution reference. The sections below retain the original ownership/development plan; TODO references describe the initial work packages rather than the current implementation status. Evidence now optionally includes entity offsets for mention-local context. Existing clinical DistilBERT label order is retained; administrative roles use schema-aware rules. Production requires local A weights and does not return canned examples.

## 1. Purpose and immediate goal

Our application will turn a doctor–patient text conversation into a partially completed CMS-1500 draft. Users will eventually review extracted information, see missing fields, edit values, preview the document, and download a PDF.

**Before the next meeting, both team members will work on the NLP pipeline. Website and PDF development will begin after the NLP integration checkpoint.** The existing Streamlit interface and sample mode are scaffolding for later integration.

This document replaces the earlier work-package suggestions with the agreed NLP-first division. Member A and Member B are placeholders; assign names before starting. No meeting date is assumed.

## 2. Current repository structure

```text
TeamProject/
├── app.py                      Streamlit input, results, editing, and downloads
├── requirements.txt            Current web dependency; add selected NLP dependencies
├── README.md                   Setup instructions and scaffold overview
├── .gitignore                  Excludes secrets and local generated files
├── claim_app/
│   ├── __init__.py             Python package marker
│   ├── schema.py               Shared data structures and allowed attribute values
│   ├── form_fields.py          Full field catalog and supported extraction categories
│   ├── form_values.py          Conservative date/value normalization
│   ├── pipeline.py             Calls processing stages in order
│   ├── preprocess.py           Splits the transcript into speaker turns
│   ├── extraction.py           Member A: local BERT candidate extraction
│   ├── ner_data.py             Span annotations and BIO token alignment
│   ├── context.py              TODO B: assertion, timing, and subject assessment
│   ├── validation.py           Existing structural checks; semantic checks to add
│   ├── mapping.py              Full-catalog mapping with explicit row/slot associations
│   ├── coding.py               TODO C: optional medical code suggestions
│   └── pdf_export.py           TODO E: actual CMS-1500 PDF generation
├── evaluation/
│   ├── __init__.py             Python package marker
│   └── metrics.py              TODO F: field metrics; add NLP metrics for Phase 1
├── tests/
│   └── test_contracts.py       Existing pipeline and mapping contract checks
├── scripts/
│   └── evaluate_nlp.py         Context and unsupported-candidate metrics
└── docs/
    └── TEAM_HANDOFF.md         This structure, ownership, and implementation plan
```

The model, medical code retrieval, actual document preview, and PDF export are not implemented. The pipeline is model-only and does not substitute canned findings.

## 3. Processing flow and shared data

```text
Transcript text
    → preprocess_transcript(text)
Turn objects
    → extract_information(turns)              [Member A]
Candidate Finding objects with evidence
    → resolve_context(turns, findings)        [Member B]
Context-assessed Finding objects
    → validate_extraction(turns, findings)    [Member B]
Issues identifying findings to block
    → map_to_form(findings, blocked_ids)      [Phase 2]
Field objects
    → web review and editing                 [Phase 2]
    → export_pdf(fields)                     [Phase 2]
```

`pipeline.py` already connects the stages, including baseline mapping. Phase 1 can test the NLP functions directly; the existing mapping need not be expanded yet.

| Structure in `schema.py` | Purpose |
| --- | --- |
| `Turn` | One source utterance: ID, speaker, and text |
| `Evidence` | Source turn ID and an exact supporting quote |
| `Finding` | Extracted value, category, evidence, assertion, timing, and subject |
| `Issue` | Target ID/key, issue kind, and explanation |
| `Field` | Form key, box, label, value, source finding IDs, and status |
| `CodeCandidate` | Optional code suggestion with version and reference |
| `PipelineResult` | Container for turns, findings, codes, fields, issues, and mode |

The key distinction is: **a Finding describes information in the conversation; a Field describes a value in the form.** A symptom or diagnosis mentioned in a conversation does not automatically become an accepted billing code.

## 4. Phase 1 ownership: before the next meeting

| Responsibility | Member A: extraction | Member B: context and semantic validation |
| --- | --- | --- |
| Main research question | How accurately can we extract documented facts with evidence? | How accurately can we interpret and verify the extracted candidates? |
| Main files | `claim_app/extraction.py` | `claim_app/context.py`, `claim_app/validation.py` |
| Input | `list[Turn]` | `list[Turn]` and `list[Finding]` |
| Output | Candidate `list[Finding]` | Assessed `list[Finding]` and validation `list[Issue]` |
| Suggested comparison | Standard BERT versus biomedical BERT, fine-tuned on the same data | Rule-based versus LLM-based context assessment/verification |
| Evaluation ownership | Extraction and evidence metrics | Context and unsupported-candidate detection metrics |

Both members contribute NLP implementation and experimental results. Member B's task includes interpreting the original transcript and checking meaning, rather than only validating JSON syntax.

Member A now uses local BERT token classification. The default training base is google-bert/bert-base-uncased; it must be fine-tuned on reviewed annotations. See the README for training and inference commands. Member B retains ownership of context/semantic validation.

### Member A: functions and deliverables

Implement the existing function:

```python
extract_information(turns: list[Turn]) -> list[Finding]
```

Responsibilities:

- Extract documented information across the full form using `form_fields.SUPPORTED_CATEGORIES`, plus intermediate symptoms, diagnoses, and procedures. See the README's full-form extraction contract for field keys, subject labels, and row/slot associations. Do not extract unsupported guesses.
- Extract relevant mentions even when negated, uncertain, historical, planned, or about a family member. Member B needs these candidates to assess context.
- Give each candidate a unique ID and exact source evidence. Keep distinct mentions separate when their contexts differ.
- Convert BERT BIO labels and character offsets into source-grounded shared dataclasses; use only categories learned from reviewed training annotations.
- Omit facts that are absent. Do not derive a birth date from age or invent missing administrative details.
- Return `[]` for a successful extraction with no supported candidates. Report local model loading and inference failures explicitly.
- Keep model configuration and credentials outside committed source code.

Leave `assertion`, `timing`, and `subject` as `None` if not assessed. If extraction already produces context labels, Member B must still independently assess or verify them.

Before the meeting, provide runnable extraction, example outputs on development data, an initial BERT model comparison, measured results, and a short error analysis.

### Member B: functions and deliverables

Implement the existing function:

```python
resolve_context(turns: list[Turn], findings: list[Finding]) -> list[Finding]
```

Assess each candidate using the source transcript:

- `assertion`: `affirmed`, `negated`, or `uncertain`.
- `timing`: `current`, `historical`, `planned`, or `unknown`.
- `subject`: `patient`, `family`, `insured`, `other_insured`, `provider`, `facility`, `insurer`, `other`, or `unknown`.

Preserve finding IDs and candidate identity. Do not silently drop candidates or create new facts. A negated symptom is a valid mention with a negative assertion, not necessarily an extraction error. Use uncertainty or unknown context when the evidence is insufficient.

Extend the existing function:

```python
validate_extraction(turns: list[Turn], findings: list[Finding]) -> list[Issue]
```

Existing checks cover IDs, empty values, literal evidence matching, and valid context labels. Add semantic checks: does the transcript support the extracted value, and are there conflicting assertions that require review? Test deliberately incorrect candidates as well as correct ones.

Each validation issue currently blocks the targeted finding from automatic mapping. Set `Issue.target` to the finding ID. Do not issue blocking errors merely because a valid mention is negated, historical, or about family; those are context labels. Do not introduce nonblocking warnings without agreeing on a schema/pipeline change.

Before the meeting, provide runnable context assessment and validation, a simple baseline and comparison, measured results, and examples of remaining failures.

## 5. How to develop independently

Member B should begin with manually written candidate findings, rather than waiting for Member A's model. Member A can test extraction without calling context resolution.

For example, given:

```text
Patient: My father has diabetes. I do not have diabetes.
```

Member A should return separate candidates with distinct IDs and evidence for each mention. Member B should label the father's condition as affirmed/family and the patient's mention as negated/patient. Neither should become an affirmed diagnosis for the patient.

A candidate can initially look like this:

```python
Finding(
    id="f1",
    category="symptom",
    value="fever",
    evidence=[Evidence(turn_id="t1", quote="I do not have a fever.")],
    assertion=None,
    timing=None,
    subject=None,
)
```

Member B returns the same finding with `assertion="negated"`, `timing="current"`, and `subject="patient"`.

Use `schema.py` as the shared contract. Agree before changing signatures, categories, or label values. Each member owns separate implementation and test files to reduce editing conflicts. BERT NER covers only categories represented in its training labels; other form fields remain blank.

## 6. Shared evaluation work

Before training, agree on span annotation rules and a small pilot set. A practical initial target is 20 synthetic or appropriately de-identified transcripts: 12 development examples and 8 held-out test examples. This is a pilot for integration and error analysis; the final evaluation should be expanded as feasible.

Each member drafts half the examples and reviews the other's labels. Resolve disagreements together. Include ordinary positive mentions, missing information, negation, suspected diagnoses, family history, past conditions, planned procedures, and conflicting facts. Do not assume generated labels are correct.

Store source turns, reference findings, exact evidence, and context labels. Separate training, validation/model-selection, and held-out test data. Do not train on validation or test annotations.

Add separate NLP metric functions to `evaluation/metrics.py`; these do not exist yet. Suggested interfaces are:

```python
evaluate_extraction(predicted: list[Finding], expected: list[Finding]) -> dict[str, float]
evaluate_context(predicted: list[Finding], expected: list[Finding]) -> dict[str, float]
```

Member A owns extraction metrics; Member B owns context metrics. Agree on their interfaces first, then integrate the additions together. The existing `evaluate_fields()` placeholder is for Phase 2 form evaluation and does not replace these metrics.

| Evaluation | Owner | Measurement |
| --- | --- | --- |
| Candidate extraction | A | Precision, recall, and F1 with an agreed matching/normalization rule |
| Source evidence | A | Turn/quote accuracy and whether the evidence supports the value |
| Context assessment | B | Accuracy for assertion, timing, and subject; report per-label errors |
| Semantic validation | B | Precision/recall for identifying deliberately unsupported candidates; supported-candidate rejection rate |
| Integrated NLP pipeline | Both | Correct contextualized findings, unsupported accepted findings, latency, and cost where available |

Document metric denominators and matching rules. For B's isolated evaluation, use the same gold candidate IDs across methods so extraction errors do not distort context accuracy. In the integrated evaluation, match predicted mentions to reference mentions rather than assuming model-generated IDs equal annotation IDs. Report both stages separately.

Add a command-line evaluation runner, for example `scripts/evaluate_nlp.py` (new file, not currently present), so results can be reproduced without the website. Save checkpoint/training settings, label vocabularies, results, and representative errors. Keep secrets out of saved outputs.

## 7. What to bring to the next meeting

- **Member A:** extraction implementation, development examples, BERT training/evaluation results, and representative extraction errors.
- **Member B:** context and semantic validation implementations, manually constructed candidate fixtures, baseline/comparison results, and representative context/validation errors.
- **Both:** reviewed annotations, fixed development/test split, shared evaluation definitions, dependency/configuration instructions, and one successful integrated run.

The meeting should review failures and resolve interface issues. It should not be the first time the two modules are connected; exchange a few candidate outputs early.

## 8. NLP completion checkpoint

Move to website development after verifying all of the following:

- [ ] Extraction and context functions run on new transcripts without `NotImplementedError`.
- [ ] Findings use the agreed schema and include source evidence.
- [ ] Context assessment preserves IDs and handles negation, uncertainty, subject, and time.
- [ ] Unsupported candidates produce validation issues and are excluded from automatic mapping.
- [ ] Extraction, context, and validation have been evaluated with documented rules and initial results.
- [ ] The integrated pipeline works without requiring the web interface.
- [ ] Remaining limitations and failure cases are documented.
- [ ] Existing contract tests are reviewed and updated appropriately.

In particular, `test_pipeline_does_not_invent_findings` currently expects an unimplemented extraction error. Replace that expectation with a controlled model stub or failure test after implementation. Model failures must never silently invent findings.

There is no arbitrary accuracy threshold at this stage. The checkpoint requires a functioning, evaluated NLP pipeline with understood limitations, not a claim that all errors are solved.

## 9. Phase 2: website, form mapping, and PDF

Once the NLP checkpoint is complete, divide application work as follows:

| Owner | Files/functions | Work |
| --- | --- | --- |
| Member A | `app.py` | Improve transcript input, extracted findings/evidence display, processing states, and errors |
| Member B | `mapping.py`: `map_to_form()`; `pdf_export.py`: `export_pdf()` | Expand agreed form mappings and generate PDF bytes from edited values |
| Both | `app.py`, `evaluation/metrics.py`: `evaluate_fields()` | Integrate document preview, missing-field display, editing, PDF download, and field-level evaluation |

The actual CMS-1500 template must be selected and inspected before PDF implementation. The current catalog covers all numbered nonreserved areas, 12 diagnosis slots, and six service rows. It is not complete claim validation. Signature fields remain manual-only. Future work should improve review and document layout rather than treating every blank field as mandatory.

Use `PipelineResult.fields` as the single source of truth for web editing and PDF export. The PDF exporter must use edited values rather than rerunning the NLP pipeline. Enable `PDF_EXPORT_READY` only after implementation and visual verification.

### Deferred optional work

`suggest_codes()` in `coding.py` remains optional and is not connected to the current pipeline. Medical code retrieval, code-set verification, multiple service lines, and broader form support can follow the core MVP. Do not let them delay the pre-meeting NLP work.

## 10. Existing checks

From the repository root:

```bash
python3 -m unittest discover -s tests -v
CLAIM_CONTEXT_BACKEND=rules python3 -m scripts.evaluate_nlp
```

The first command checks existing contracts. The second scores context and unsupported-candidate detection. Neither is a complete claim-form evaluation. Each member should add focused tests and reproducible evaluation commands for their implementation.
