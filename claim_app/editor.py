"""Validate manual changes transactionally and refresh draft consistency issues."""
from dataclasses import replace
from datetime import datetime, timezone

from .form_fields import FIELD_BY_KEY
from .form_values import normalize_value
from .schema import Field, Issue


def normalize_field(key: str, value: str) -> str:
    if key not in FIELD_BY_KEY:
        raise ValueError(f'Unknown field: {key}')
    if not value.strip():
        return ''
    result = normalize_value(value, FIELD_BY_KEY[key].kind)
    if key in {'birth_date', 'insured_birth_date'}:
        if result > datetime.now(timezone.utc).date().isoformat():
            raise ValueError('A birth date cannot be in the future.')
    return result


def apply_edits(fields: list[Field], values: dict[str, str]) -> list[Field]:
    """Reject the entire section on errors; never partially save invalid entries."""
    by_key = {f.key: f for f in fields}
    normalized, errors = {}, []
    for key, value in values.items():
        try:
            if key not in by_key:
                raise ValueError('This field is not part of the current draft.')
            normalized[key] = normalize_field(key, value)
        except ValueError as exc:
            errors.append(f'{key}: {exc}')
    if errors:
        raise ValueError('\n'.join(errors))
    result = []
    for item in fields:
        if item.key in normalized and (normalized[item.key] != item.value or item.status == 'review_required'):
            value = normalized[item.key]
            result.append(replace(item, value=value, status='user_entered' if value else 'missing', source_ids=[]))
        else:
            result.append(item)
    return result


def draft_issues(fields: list[Field]) -> list[Issue]:
    """Cross-field checks for both model suggestions and manual edits."""
    values = {f.key: f.value for f in fields}
    issues = []
    for key, value in values.items():
        if value:
            try:
                normalize_field(key, value)
            except ValueError as exc:
                issues.append(Issue(key, 'invalid_format', str(exc)))
    dates = [('unable_work_from', 'unable_work_to'), ('hospitalization_from', 'hospitalization_to')]
    for row in range(1, 7):
        suffix = '' if row == 1 else f'_{row}'
        dates.append(('service_date' + suffix, 'service_end_date' + suffix))
        pointer = values.get('diagnosis_pointer' + suffix, '')
        for letter in pointer:
            diagnosis = 'diagnosis_code' if letter == 'A' else f'diagnosis_code_{letter.lower()}'
            if not values.get(diagnosis):
                issues.append(Issue('diagnosis_pointer' + suffix, 'unresolved_pointer', f'Diagnosis slot {letter} is blank.'))
    for start, end in dates:
        if values.get(start) and values.get(end):
            try:
                if normalize_field(start, values[start]) > normalize_field(end, values[end]):
                    issues.append(Issue(end, 'date_order', 'The end date must not be before the start date.'))
            except ValueError:
                pass
    return issues
