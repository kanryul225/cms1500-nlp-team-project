"""Optional extension, disabled in the MVP pipeline."""
from .schema import CodeCandidate, Finding


def suggest_codes(findings: list[Finding]) -> list[CodeCandidate]:
    """TODO C: retrieve supported candidates using versioned code resources.

    Include code-set version and resource reference. Candidates remain separate
    from form fields until reviewed. An empty result is a valid abstention.
    """
    raise NotImplementedError("TODO C: implement suggest_codes in coding.py (optional)")
