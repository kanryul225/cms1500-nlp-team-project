"""TODO F: field-level evaluation independent of the web UI."""


def evaluate_fields(predicted: dict[str, str], expected: dict[str, str]) -> dict[str, float]:
    """Use all expected keys; normalize values with documented rules.

    Report populated-field precision/recall/F1, missing-field correctness, and
    unsupported-fill rate separately. State the denominator for each metric.
    Empty/empty matches must not inflate populated-field accuracy. Missing keys
    and extra predictions need explicit treatment. Use held-out annotations.
    """
    raise NotImplementedError("TODO F: implement evaluate_fields in evaluation/metrics.py")
