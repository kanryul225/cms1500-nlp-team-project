"""Deterministic synthetic fixture, NOT model inference or evaluation data."""
from .schema import Evidence, Finding

SAMPLE_TRANSCRIPT = """Doctor: Please tell me your name.
Patient: My name is Alex Example.
Doctor: What brings you in today?
Patient: I have had a cough for five days. I do not have a fever.
Doctor: I suspect an upper respiratory infection. We may do a chest X-ray next week.
"""


def demo_findings() -> list[Finding]:
    return [
        Finding("f1", "patient_name", "Alex Example", [Evidence("t2", "My name is Alex Example.")], "affirmed", "current", "patient"),
        Finding("f2", "symptom", "cough", [Evidence("t4", "I have had a cough for five days.")], "affirmed", "current", "patient"),
        Finding("f3", "symptom", "fever", [Evidence("t4", "I do not have a fever.")], "negated", "current", "patient"),
        Finding("f4", "diagnosis", "upper respiratory infection", [Evidence("t5", "I suspect an upper respiratory infection.")], "uncertain", "current", "patient"),
        Finding("f5", "procedure", "chest X-ray", [Evidence("t5", "We may do a chest X-ray next week.")], "uncertain", "planned", "patient"),
    ]
