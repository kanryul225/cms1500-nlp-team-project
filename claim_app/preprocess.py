"""Implemented baseline; extend speaker aliases here if the team needs them."""
import re
from .schema import Turn


def preprocess_transcript(text: str) -> list[Turn]:
    """Preserve wording for evidence checks; keep unlabelled lines as unknown."""
    turns: list[Turn] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        # Preserve support for Korean speaker aliases using Unicode escapes.
        match = re.match(
            r"^(Doctor|Patient|Provider|Clinician|\uC758\uC0AC|\uD658\uC790)\s*:\s*(.*)$",
            line,
            re.I,
        )
        if match:
            speaker, body = match.group(1).lower(), match.group(2)
            speaker = {"\uC758\uC0AC": "doctor", "\uD658\uC790": "patient"}.get(speaker, speaker)
            if not body.strip():
                continue
        else:
            speaker, body = "unknown", line
        turns.append(Turn(f"t{len(turns) + 1}", speaker, body))
    if not turns:
        raise ValueError("Please enter a conversation transcript.")
    return turns
