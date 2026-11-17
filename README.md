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

Keep the default transcript and select `Sample demo`, then run the pipeline. This mode **returns predefined sample findings** and does not analyze arbitrary conversations. It rejects modified transcripts. After implementing the model pipeline, switch to `Model (not implemented)`. Add model dependencies after the team selects a model.

Check the module connections without installing web dependencies or making API calls:

```bash
python3 -m scripts.smoke_demo
python3 -m unittest discover -s tests -v
```

## Implementation status

| Feature | Status |
| --- | --- |
| Transcript input and speaker splitting | Implemented |
| Sample end-to-end flow | Implemented; no model inference |
| Evidence quote checks | Implemented; semantic support checks still needed |
| Basic field mapping, missing-field display, web editing | Implemented |
| JSON download reflecting edited values | Implemented |
| Model extraction and context resolution | TODO A/B |
| Semantic conflicts, dates, codes, and manual input validation | TODO D extensions |
| Actual CMS-1500 document preview and PDF download | TODO E; download button disabled |
| Medical code suggestions | TODO C; optional and not connected to the pipeline |
| Quantitative evaluation | TODO F |

The missing-field list covers **only the 10 currently defined fields**. Official required-field checks and complete claim validation are not implemented. Multiple service lines, multiple diagnoses, and diagnosis pointers will require further schema design.

## Repository layout

```text
app.py                      Web input, results, editing, and downloads
claim_app/
  schema.py                 Shared input/output contracts
  pipeline.py               Pipeline orchestration
  preprocess.py             Conversation turn splitting
  extraction.py             TODO A: model-based information extraction
  context.py                TODO B: contextual interpretation
  coding.py                 TODO C: code suggestions (optional)
  validation.py             TODO D: validation extensions; evidence checks exist
  mapping.py                Field definitions and baseline mapping
  pdf_export.py             TODO E: actual document generation
  demo.py                   Fixed sample for checking module connections
evaluation/
  metrics.py                TODO F: evaluation metrics
scripts/smoke_demo.py        Dependency-free sample pipeline
tests/test_contracts.py      Module contract checks
docs/TEAM_HANDOFF.md         Task allocation and acceptance criteria
requirements.txt            Web interface dependencies
```

## Integration contracts

```text
preprocess_transcript(text) → list[Turn]
extract_information(turns) → list[Finding]        # TODO A
resolve_context(turns, findings) → list[Finding]  # TODO B
validate_extraction(turns, findings) → list[Issue]
map_to_form(findings, blocked_ids) → (list[Field], list[Issue])
Edit result.fields in the web interface
export_pdf(result.fields) → bytes                # TODO E
```

- `run_pipeline(text)` defaults to model mode and explicitly reports unimplemented functions. It never silently substitutes demo findings.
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
