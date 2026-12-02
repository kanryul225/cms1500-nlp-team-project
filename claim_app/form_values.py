"""Conservative value normalization; not code-set or payer validation."""
from datetime import datetime
from decimal import Decimal, InvalidOperation
import re


def normalize_value(value: str, kind: str) -> str:
    """Raise ValueError when a value needs review; never guess missing data."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("A nonempty string is required.")
    value = value.strip()
    if kind == "boolean":
        choices = {"yes": "Yes", "true": "Yes", "1": "Yes", "no": "No", "false": "No", "0": "No"}
        if value.lower() not in choices:
            raise ValueError("An explicit Yes or No value is required.")
        return choices[value.lower()]
    if kind == "date":
        for pattern in ("%Y-%m-%d", "%m/%d/%Y"):
            try:
                return datetime.strptime(value, pattern).date().isoformat()
            except ValueError:
                pass
        raise ValueError("Provide YYYY-MM-DD or MM/DD/YYYY; ambiguous or relative dates require review.")
    choices = {
        "sex": {"m": "M", "male": "M", "f": "F", "female": "F"},
        "relationship": {x.lower(): x for x in ("Self", "Spouse", "Child", "Other")},
        "tax_id_type": {"ssn": "SSN", "ein": "EIN"},
        "icd_indicator": {"0": "0", "9": "9"},
        "insurance_type": {x.lower(): x for x in ("Medicare", "Medicaid", "TRICARE", "CHAMPVA", "Group Health Plan", "FECA Black Lung", "Other")},
    }
    if kind in choices:
        if value.lower() not in choices[kind]:
            raise ValueError(f"Unsupported {kind} value; manual review is required.")
        return choices[kind][value.lower()]
    if kind in {"money", "units"}:
        try:
            number = Decimal(value)
            if not number.is_finite() or number < 0 or (kind == "units" and number == 0):
                raise ValueError("A finite nonnegative amount or positive unit count is required.")
            if kind == "money" and number != number.quantize(Decimal("0.01")):
                raise ValueError("Monetary values may have at most two decimal places.")
            return format(number, ".2f") if kind == "money" else format(number, "f")
        except InvalidOperation:
            raise ValueError("Use an ordinary numeric value without currency symbols or separators.") from None
    if kind == "npi" and not re.fullmatch(r"[0-9]{10}", value):
        raise ValueError("An NPI must contain ten digits; registry/checksum verification is not implemented.")
    if kind == "code" and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.]{2,7}", value):
        raise ValueError("A documented billing code is required, not a clinical description; code-set verification remains separate.")
    if kind == "pointer":
        value = value.upper()
        if not re.fullmatch(r"[A-L]{1,4}", value) or len(set(value)) != len(value):
            raise ValueError("Use one to four distinct diagnosis letters A-L, without separators.")
    return value
