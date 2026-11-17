"""Dependency-free check of wiring, editing, and the evidence gate."""
import json
from dataclasses import asdict
from claim_app.demo import SAMPLE_TRANSCRIPT
from claim_app.pipeline import run_pipeline

result = run_pipeline(SAMPLE_TRANSCRIPT, mode="demo")
print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
