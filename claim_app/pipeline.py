"""Single public entry point for the UI, CLI, and later experiments."""
from .context import resolve_context
from .extraction import extract_information
from .mapping import map_to_form
from .preprocess import preprocess_transcript
from .schema import PipelineResult
from .validation import validate_extraction


def run_pipeline(text: str, *, mode: str = "model") -> PipelineResult:
    if mode != "model":
        raise ValueError(f"Unknown mode: {mode}")
    turns = preprocess_transcript(text)
    findings = resolve_context(turns, extract_information(turns))
    issues = validate_extraction(turns, findings)
    fields, mapping_issues = map_to_form(findings, {issue.target for issue in issues})
    return PipelineResult(turns, findings, [], fields, issues + mapping_issues, mode)
