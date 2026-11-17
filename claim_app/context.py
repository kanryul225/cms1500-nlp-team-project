"""TODO B: assertion, temporal context, and subject resolution."""
from .schema import Finding, Turn


def resolve_context(turns: list[Turn], findings: list[Finding]) -> list[Finding]:
    """Return the same finding IDs with assertion/timing/subject assessed.

    Distinguish negation, suspected diagnoses, family history, past conditions,
    and planned vs performed procedures. Keep uncertainty when unresolved.
    If extraction already populates these, validate that output here instead
    of making a second model call. Do not add facts without source evidence.
    """
    raise NotImplementedError("TODO B: implement resolve_context in context.py")
