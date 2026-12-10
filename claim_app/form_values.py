"""Conservative value normalization; not code-set or payer validation."""
from decimal import Decimal, InvalidOperation
import re
from .dates import normalize_date


def normalize_value(value: str, kind: str) -> str:
    """Raise ValueError when a value needs review; never guess missing data."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("A nonempty string is required.")
    value = " ".join(value.split())
    if kind == "state":
        if value.lower() in STATES:
            return STATES[value.lower()]
        if value.upper() in set(STATES.values()) | {"AA", "AE", "AP"}:
            return value.upper()
        raise ValueError("Use a US state or territory name or its two-letter abbreviation.")
    if kind == "zip":
        if not re.fullmatch(r"[0-9]{5}(?:-[0-9]{4})?", value):
            raise ValueError("Use a five-digit ZIP or ZIP+4; leading zeros must be retained.")
        return value
    if kind == "phone":
        if not re.fullmatch(r"\+?1?[0-9 () .-]+", value):
            raise ValueError("Use a ten-digit US phone number, optionally prefixed with +1.")
        digits = re.sub(r"\D", "", value)
        if len(digits) == 11 and digits.startswith("1"):
            digits = digits[1:]
        if len(digits) != 10:
            raise ValueError("Use a ten-digit US phone number, optionally prefixed with +1.")
        return f"({digits[:3]}) {digits[3:6]}-{digits[6:]}"
    if kind == "boolean":
        choices = {"yes": "Yes", "true": "Yes", "1": "Yes", "no": "No", "false": "No", "0": "No"}
        if value.lower() not in choices:
            raise ValueError("An explicit Yes or No value is required.")
        return choices[value.lower()]
    if kind == "date":
        return normalize_date(value)
    choices = {
        "sex": {"m": "M", "male": "M", "f": "F", "female": "F"},
        "relationship": {x.lower(): x for x in ("Self", "Spouse", "Child", "Other")},
        "tax_id_type": {"ssn": "SSN", "ein": "EIN"},
        "icd_indicator": {"0": "0", "9": "9"},
        "insurance_type": ({x.lower(): x for x in ("Medicare", "Medicaid", "TRICARE", "CHAMPVA", "Group Health Plan", "FECA Black Lung", "Other")} | {"group": "Group Health Plan", "feca": "FECA Black Lung"}),
    }
    if kind in choices:
        if value.lower() not in choices[kind]:
            raise ValueError(f"Unsupported {kind} value; manual review is required.")
        return choices[kind][value.lower()]
    if kind in {"money", "units"}:
        if kind == "money":
            value = re.sub(r"^(?:USD\s*|\$\s*)", "", value, flags=re.I)
            if "," in value:
                if not re.fullmatch(r"[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]{1,2})?", value):
                    raise ValueError("Use correctly grouped currency such as $1,250.50.")
                value = value.replace(",", "")
        if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", value):
            raise ValueError("Use an ordinary nonnegative numeric value, without exponent notation.")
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
        value = re.sub(r"[ ,]+", "", value.upper())
        if not re.fullmatch(r"[A-L]{1,4}", value) or len(set(value)) != len(value):
            raise ValueError("Use one to four distinct diagnosis letters A-L, without separators.")
    return value


# CMS-1500 is a US form; full state names are normalized without guessing cities.
_STATE_NAMES = "Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|District of Columbia|Florida|Georgia|Hawaii|Idaho|Illinois|Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland|Massachusetts|Michigan|Minnesota|Mississippi|Missouri|Montana|Nebraska|Nevada|New Hampshire|New Jersey|New Mexico|New York|North Carolina|North Dakota|Ohio|Oklahoma|Oregon|Pennsylvania|Rhode Island|South Carolina|South Dakota|Tennessee|Texas|Utah|Vermont|Virginia|Washington|West Virginia|Wisconsin|Wyoming|Puerto Rico|Guam|US Virgin Islands|American Samoa|Northern Mariana Islands"
_STATE_CODES = "AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY PR GU VI AS MP"
STATES = dict(zip((s.lower() for s in _STATE_NAMES.split('|')), _STATE_CODES.split()))
