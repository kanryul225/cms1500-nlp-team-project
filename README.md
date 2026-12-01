# Conversation → Claim Draft

A **team project scaffold** for doctor–patient conversation → NLP extraction → editing a subset of CMS-1500 fields → PDF export. No extraction model or medical code retrieval is connected yet.

## Getting started

Use Python 3.10 or later. Run these commands from the project directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Paste a doctor–patient transcript and run the pipeline. Extraction (TODO A) is not implemented yet, so model runs raise `NotImplementedError`. Context resolution (TODO B) is implemented and can be tested on its own.

Check contracts and context/validation without the web interface:

```bash
python3 -m unittest discover -s tests -v
CLAIM_CONTEXT_BACKEND=rules python3 -m scripts.evaluate_nlp
```

Fine-tune the NLP_HW2 DistilBERT heads for assertion, timing, and subject (optional; needs the extra packages in `requirements.txt`). Training uses 200 handwritten mentions in `claim_app/context_data.py` (160 development, 40 held-out paraphrases):

```bash
python3 -m scripts.train_context --training-type all_training --epochs 12
```

`resolve_context()` uses those checkpoints when `CLAIM_CONTEXT_BACKEND=distilbert` or `auto`. Without checkpoints, `auto` falls back to the rule-based baseline. Set `CLAIM_CONTEXT_BACKEND=rules` to force the baseline.

## Implementation status

| Feature | Status |
| --- | --- |
| Transcript input and speaker splitting | Implemented |
| Sample end-to-end flow | Removed; pipeline is model-only |
| Evidence quote checks | Implemented, including semantic value-support checks |
| Basic field mapping, missing-field display, web editing | Implemented |
| JSON download reflecting edited values | Implemented |
| Model extraction | TODO A |
| Context resolution | Implemented (DistilBERT from NLP_HW2 + rule baseline) |
| Semantic conflicts, dates, codes, and manual input validation | Semantic support/conflicts implemented; dates/codes/manual input remain TODO D |
| Actual CMS-1500 document preview and PDF download | TODO E; download button disabled |
| Medical code suggestions | TODO C; optional and not connected to the pipeline |
| Quantitative evaluation | Extraction and context metrics implemented; field metrics remain TODO F |

The missing-field list covers **only the 10 currently defined fields**. Official required-field checks and complete claim validation are not implemented. Multiple service lines, multiple diagnoses, and diagnosis pointers will require further schema design.

## Repository layout

```text
app.py                      Web input, results, editing, and downloads
claim_app/
  schema.py                 Shared input/output contracts
  pipeline.py               Pipeline orchestration
  preprocess.py             Conversation turn splitting
  extraction.py             TODO A: model-based information extraction
  context.py                Context labels via DistilBERT or rules
  context_data.py           200 handwritten DistilBERT mentions
  distilbert.py             NLP_HW2 DistilBERT trainer/loader
  coding.py                 TODO C: code suggestions (optional)
  validation.py             Evidence, semantic support, assertion conflicts
  mapping.py                Field definitions and baseline mapping
  pdf_export.py             TODO E: actual document generation
evaluation/
  metrics.py                Extraction/context metrics; TODO F field metrics
scripts/train_context.py     Fine-tune DistilBERT context heads
scripts/evaluate_nlp.py      Context and unsupported-candidate metrics
tests/test_contracts.py      Module contract checks
tests/test_context.py        Context-label checks
tests/test_validation.py     Semantic validation checks
docs/TEAM_HANDOFF.md         Task allocation and acceptance criteria
requirements.txt            Web and DistilBERT dependencies
```

## Integration contracts

```text
preprocess_transcript(text) → list[Turn]
extract_information(turns) → list[Finding]        # TODO A
resolve_context(turns, findings) → list[Finding]  # DistilBERT or rules
validate_extraction(turns, findings) → list[Issue]
map_to_form(findings, blocked_ids) → (list[Field], list[Issue])
Edit result.fields in the web interface
export_pdf(result.fields) → bytes                # TODO E
```

- `run_pipeline(text)` runs model mode and explicitly reports unimplemented functions. It does not substitute canned findings.
- The extraction owner must convert model responses into `Finding` objects. Dataclasses do not enforce external JSON types at runtime, so response parsing and schema validation belong to TODO A.
- Each `Finding` has a unique ID, source turn ID, and exact evidence quote. Findings with invalid evidence are blocked from automatic mapping. A matching quote alone does not prove that the extracted value is supported semantically.
- Automatic mapping requires assessed assertion, timing, and subject. Symptoms, diagnosis descriptions, and planned procedures are not inserted into code fields.
- `PipelineResult.fields` is the single source of truth for form values. The PDF exporter receives **the fields edited in the web interface** rather than rerunning extraction or reading the original model response.
- Use `""` for empty field values, omit findings for missing facts, and use `None` for unassessed context. Do not invent confidence values that resemble calibrated probabilities.
- Keep code suggestions separate as `CodeCandidate` objects. They are not automatically accepted or inserted into form fields.
- Agree with the team before changing `schema.py` or function signatures. Owners can independently implement function bodies and prompts.

See [docs/TEAM_HANDOFF.md](docs/TEAM_HANDOFF.md) for task assignments and acceptance criteria.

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

Member B should switch to `origin/feature/context-validation` instead. Open a pull request into `main` and ask the other member to review it. Pull the latest `main` before starting new work. Keep API keys in local environment variables; do not commit credentials.

The one-page overview is in `output/pdf/team_project_structure_and_nlp_plan.pdf`. Complete and evaluate the NLP pipeline before expanding the web interface and PDF features.
