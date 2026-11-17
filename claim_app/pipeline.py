"""Single public entry point for the UI, CLI, and later experiments."""
from .context import resolve_context
from .demo import SAMPLE_TRANSCRIPT, demo_findings
from .extraction import extract_information
from .mapping import map_to_form
from .preprocess import preprocess_transcript
from .schema import PipelineResult
from .validation import validate_extraction


def run_pipeline(text: str, *, mode: str = "model") -> PipelineResult:
    turns = preprocess_transcript(text)
    if mode == "demo":
        if text.strip() != SAMPLE_TRANSCRIPT.strip():
            raise ValueError("Demo mode only supports the supplied sample transcript. Use model mode after implementing the model pipeline.")
        findings = demo_findings()
    elif mode == "model":
        findings = resolve_context(turns, extract_information(turns))
    else:
        raise ValueError(f"Unknown mode: {mode}")
    issues = validate_extraction(turns, findings)
    fields, mapping_issues = map_to_form(findings, {issue.target for issue in issues})
    return PipelineResult(turns, findings, [], fields, issues + mapping_issues, mode)
