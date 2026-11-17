"""TODO A: model-backed information extraction."""
from .schema import Finding, Turn


def extract_information(turns: list[Turn]) -> list[Finding]:
    """Extract only documented facts with unique IDs and verbatim evidence.

    Categories and output types are defined in schema.py. Missing facts must
    produce no finding. Age must not be converted into an invented birth date.
    Load API credentials from environment/secrets, never from source code.
    This function may also populate context attributes in a single model call.
    """
    raise NotImplementedError("TODO A: implement extract_information in extraction.py")
