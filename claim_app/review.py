"""Readable issue summaries; raw diagnostics remain in PipelineResult and JSON."""
from collections import defaultdict
from .form_fields import CLINICAL_CATEGORIES

_NORMAL_EXCLUSIONS = {'subject_mismatch', 'manual_only', 'historical_detail', 'negated_detail'}


def summarize_review(result, issues):
    findings = {f.id: f for f in result.findings}
    fields = {f.key: f for f in result.fields}
    grouped = defaultdict(lambda: {'values': [], 'sources': [], 'count': 0})
    counts = {'field_keys': set(), 'finding_ids': set(), 'excluded_ids': set()}
    for issue in {(i.target, i.kind, i.message): i for i in issues}.values():
        finding = findings.get(issue.target)
        field = fields.get(issue.target)
        if issue.kind in _NORMAL_EXCLUSIONS:
            kind = 'Excluded information'
            counts['excluded_ids'].add(issue.target)
        elif field:
            kind = 'Form field to review'
            counts['field_keys'].add(field.key)
        else:
            kind = 'Extracted information to review'
            counts['finding_ids'].add(issue.target)
        label = field.label if field else (finding.category.replace('_', ' ').title() if finding else issue.target)
        # Multiple findings about the same fact share one review row, with every
        # source retained. Different field values remain visible as alternatives.
        identity = finding.value.casefold().strip() if finding and finding.category in CLINICAL_CATEGORIES else ''
        group = grouped[(kind, label, issue.kind, issue.message, identity)]
        group['count'] += 1
        if finding:
            group['values'].append(finding.value)
            group['sources'].extend(e.quote for e in finding.evidence)
        elif field:
            related = [findings[id_] for id_ in field.source_ids if id_ in findings]
            group['values'].extend(f.value for f in related)
            group['sources'].extend(e.quote for f in related for e in f.evidence)
    rows = []
    for (kind, label, code, message, _), group in grouped.items():
        rows.append({'Type': kind, 'Item': label,
                     'Values': ' | '.join(dict.fromkeys(group['values'])),
                     'Reason': message,
                     'Source': '\n'.join(dict.fromkeys(group['sources'])),
                     'Findings': group['count']})
    return rows, {key: len(value) for key, value in counts.items()}
