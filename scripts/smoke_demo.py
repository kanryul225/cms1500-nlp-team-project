"""Explicit fixture wiring check, without checkpoints or production demo mode."""
import json
from dataclasses import asdict
from unittest.mock import patch

from claim_app.demo import SAMPLE_TRANSCRIPT, demo_findings
from claim_app.pipeline import run_pipeline

# A fixture is injected only in this diagnostic script. Production extraction
# never returns canned findings, and run_pipeline accepts model mode only.
with patch.dict('os.environ', {'CLAIM_CONTEXT_BACKEND': 'rules'}), patch(
    'claim_app.pipeline.extract_information', return_value=demo_findings()
):
    result = run_pipeline(SAMPLE_TRANSCRIPT)
print(json.dumps({'diagnostic_fixture': True, 'result': asdict(result)}, ensure_ascii=False, indent=2))
