"""Synthetic BIO data for CMS-1500 admin spans NER currently treats as O.

Templates vary by split. Values are inserted with tracked offsets. This is a
development corpus, not clinical ground truth. Phone numbers, member IDs, and
insurer names are labeled here; they remain unlabeled in the 13-label set.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import date
import hashlib
import json
from pathlib import Path
import random

from claim_app.form_values import STATES
from claim_app.ner_data import load_annotations, make_labels
from scripts.build_synthea_ner import render

# Three disjoint wording banks, one per split. Keys match values() facts.
PATTERNS = {
    "insurer": [
        [
            "My insurer is {payer_name}. Insurance type is {insurance_type}. Insurance plan is {plan_name}.",
            "I am covered by {payer_name}. The type of insurance is {insurance_type}. The plan name is {plan_name}.",
        ],
        [
            "The insurance company is {payer_name}. Insurance type is {insurance_type}. My plan is called {plan_name}.",
            "{payer_name} is my health insurer. Type of insurance: {insurance_type}. Plan: {plan_name}.",
        ],
        [
            "For the payer, use {payer_name}. Insurance type reads {insurance_type}. The benefit plan is {plan_name}.",
            "Coverage is through {payer_name}; type of insurance {insurance_type}; plan name {plan_name}.",
        ],
    ],
    "payer_address": [
        [
            "Insurance address is {payer_address}. Insurance city is {payer_city}. Insurance state is {payer_state}. Insurance zip is {payer_zip}.",
            "The insurer street address is {payer_address}, city {payer_city}, state {payer_state}, postal code {payer_zip}.",
        ],
        [
            "Insurance company address is {payer_address}. Insurance city is {payer_city}. Insurance state is {payer_state}. Insurance zip is {payer_zip}.",
            "Mail the claim to {payer_address} in {payer_city}, {payer_state} {payer_zip}.",
        ],
        [
            "Payer address is {payer_address}; payer city {payer_city}; payer state {payer_state}; payer zip {payer_zip}.",
            "The carrier location is {payer_address}, {payer_city}, {payer_state}, ZIP {payer_zip}.",
        ],
    ],
    "insured": [
        [
            "The insured name is {insured_name}. Insured sex is {insured_sex}. Insured birth date is {insured_birth}.",
            "Insured name is {insured_name}. The insured's sex is {insured_sex}. The insured date of birth is {insured_birth}.",
        ],
        [
            "Record the insured as {insured_name}, insured sex {insured_sex}, insured birth date {insured_birth}.",
            "Policyholder name is {insured_name}. Insured gender is {insured_sex}. Insured DOB is {insured_birth}.",
        ],
        [
            "For Box 4 the insured name is {insured_name}. Insured sex: {insured_sex}. Insured birthday: {insured_birth}.",
            "The subscriber is {insured_name}; insured sex {insured_sex}; insured date of birth {insured_birth}.",
        ],
    ],
    "insured_address": [
        [
            "Insured address is {insured_address}. Insured city is {insured_city}. Insured state is {insured_state}. Insured zip is {insured_zip}.",
            "The insured street address is {insured_address} in {insured_city}, {insured_state} {insured_zip}.",
        ],
        [
            "Insured's address is {insured_address}. Insured city is {insured_city}. Insured state is {insured_state}. Insured zip is {insured_zip}.",
            "Policyholder lives at {insured_address}, {insured_city}, {insured_state}, ZIP {insured_zip}.",
        ],
        [
            "Box 7 street is {insured_address}; insured city {insured_city}; insured state {insured_state}; insured zip {insured_zip}.",
            "The insured residence is {insured_address} / {insured_city} / {insured_state} / {insured_zip}.",
        ],
    ],
    "ids": [
        [
            "Insurer ID is {insured_id}. Policy number is {policy}.",
            "My member ID is {insured_id} and the group number is {policy}.",
        ],
        [
            "The ID on my insurance card is {insured_id}. Policy number is {policy}.",
            "Insurance number is {insured_id}. Group number is {policy}.",
        ],
        [
            "Insured ID reads {insured_id}. The policy/group number is {policy}.",
            "Card identifier {insured_id}; policy {policy}.",
        ],
    ],
    "phones": [
        [
            "My phone number is {patient_phone}. Insurance telephone is {insured_phone}.",
            "The patient phone is {patient_phone}. The insured phone number is {insured_phone}.",
        ],
        [
            "Call me at {patient_phone}. Insurer telephone is {insured_phone}.",
            "My cell is {patient_phone}. Insurance phone is {insured_phone}.",
        ],
        [
            "Patient telephone number is {patient_phone}. Insured telephone is {insured_phone}.",
            "Contact the patient at {patient_phone}; the insurance phone is {insured_phone}.",
        ],
    ],
    "referring": [
        [
            "The referring provider is {ref_name}. Referring provider NPI is {ref_npi}.",
            "The ordering physician is {ref_name}. Ordering provider NPI is {ref_npi}.",
        ],
        [
            "Referring doctor name is {ref_name}. Referring NPI is {ref_npi}.",
            "The supervising provider is {ref_name}. Supervising physician NPI is {ref_npi}.",
        ],
        [
            "Ordering provider name is {ref_name}, and the ordering provider NPI is {ref_npi}.",
            "We were sent by {ref_name}. The referring provider NPI is {ref_npi}.",
        ],
    ],
    "work_dates": [
        [
            "I was unable to work from {work_from} to {work_to}.",
            "I was off work from {work_from} through {work_to}.",
        ],
        [
            "I was out of work from {work_from} until {work_to}.",
            "Unable to work from {work_from} to {work_to}.",
        ],
        [
            "I could not work from {work_from} to {work_to}.",
            "Off work {work_from} through {work_to}.",
        ],
    ],
    "hospital": [
        [
            "I was hospitalized from {hosp_from} to {hosp_to}.",
            "I was admitted to the hospital from {hosp_from} through {hosp_to}.",
        ],
        [
            "Hospitalization from {hosp_from} to {hosp_to}.",
            "I was admitted on {hosp_from} until {hosp_to}.",
        ],
        [
            "The hospital stay was from {hosp_from} to {hosp_to}.",
            "Hospitalized {hosp_from} through {hosp_to}.",
        ],
    ],
    "codes": [
        [
            "The procedure code is {px_code}. The diagnosis code is {dx_code}.",
            "We billed procedure code {px_code} with diagnosis code {dx_code}.",
        ],
        [
            "The CPT/HCPCS code is {px_code}. The ICD code is {dx_code}.",
            "Documented procedure code {px_code}. Documented diagnosis code {dx_code}.",
        ],
        [
            "HCPCS {px_code} was used. ICD-10 {dx_code} was entered.",
            "Billing code {px_code} for the service; diagnosis code {dx_code}.",
        ],
    ],
}

NAMES = [
    (["Harper", "Jordan", "Casey", "Riley", "Avery", "Quinn"],
     ["Nguyen", "Lee", "Morgan", "Patel", "Brooks", "Diaz"]),
    (["Sam", "Taylor", "Jamie", "Cameron", "Reese", "Drew"],
     ["Walsh", "Khan", "Ortiz", "Bennett", "Cole", "Ng"]),
    (["Alex", "Robin", "Dana", "Kai", "Eden", "Logan"],
     ["Pruitt", "Shah", "Vance", "Kim", "Frost", "Ali"]),
]
PAYERS = [
    ["Medicare", "Medicaid", "Blue Cross Blue Shield", "Harvard Pilgrim", "Aetna"],
    ["UnitedHealthcare", "Cigna", "Kaiser", "Humana", "Tufts Health"],
    ["Anthem", "Molina", "Oscar", "Emblem", "Tricare East"],
]
PLANS = [
    ["Medicare Part B", "PPO Gold", "HMO Plus", "Silver Care"],
    ["Medicare Advantage", "PPO Bronze", "HMO Basic", "Gold Plus"],
    ["Part A and B", "Open Access", "Choice POS", "Essential HMO"],
]
TYPES = [
    ["Medicare", "Medicaid", "Group Health Plan", "Other"],
    ["TRICARE", "CHAMPVA", "Medicare", "Group Health Plan"],
    ["Medicaid", "Other", "FECA Black Lung", "TRICARE"],
]
CITIES = [
    ["Providence", "Boston", "Baltimore", "Quincy"],
    ["Cambridge", "Albany", "Hartford", "Newark"],
    ["Portland", "Dayton", "Austin", "Tacoma"],
]
STREETS = ["Wickenden Street", "Oak Street", "Pine Avenue", "Harbor Road", "Summer Street", "Security Boulevard"]
PX = [["E0114", "G0008", "99213"], ["G0009", "A0429", "99223"], ["E0601", "G0438", "99214"]]
DX = [["S93.402A", "Z23", "J18.9"], ["J45.909", "R05.9", "M25.562"], ["I10", "E11.9", "S93.401A"]]


def _date_string(rng, start=1950, end=2005):
    formats = ["%Y-%m-%d", "%m/%d/%Y", "%B %d, %Y", "%b %d, %Y", "%d %B %Y"]
    value = date(rng.randint(start, end), rng.randint(1, 12), rng.randint(1, 28))
    return value.strftime(rng.choice(formats)).replace(" 0", " ")


def _phone(rng):
    area = rng.choice([401, 617, 800, 212, 415, 919])
    rest = rng.randint(1000, 9999)
    if rng.randrange(2):
        return f"({area}) 555-{rest}"
    return f"{area}-555-{rest}"


def values_for(split_index, i, rng, names):
    state_name, state_code = rng.choice(list(STATES.items()))
    insured_state_name, insured_state_code = rng.choice(list(STATES.items()))
    base = split_index * 20000 + i + 21
    return {
        "payer_name": (rng.choice(PAYERS[split_index]), "payer_name"),
        "insurance_type": (rng.choice(TYPES[split_index]), "insurance_type"),
        "plan_name": (rng.choice(PLANS[split_index]), "plan_name"),
        "payer_address": (f"{base} {rng.choice(STREETS)}", "payer_address"),
        "payer_city": (rng.choice(CITIES[split_index]), "payer_city"),
        "payer_state": (state_name.title() if i % 2 else state_code, "payer_state"),
        "payer_zip": (f"{rng.randint(1000, 99999):05d}", "payer_zip"),
        "insured_name": (rng.choice(names), "insured_name"),
        "insured_sex": (rng.choice(["female", "male", "F", "M"]), "insured_sex"),
        "insured_birth": (_date_string(rng), "insured_birth_date"),
        "insured_address": (f"{base + 3} {rng.choice(STREETS)}", "insured_address"),
        "insured_city": (rng.choice(CITIES[split_index]), "insured_city"),
        "insured_state": (insured_state_name.title() if i % 3 else insured_state_code, "insured_state"),
        "insured_zip": (f"{rng.randint(1000, 99999):05d}", "insured_zip"),
        "insured_id": (f"{rng.choice(['1EG', 'BCBS', 'HP', 'MEM'])}{base:05d}", "insured_id"),
        "policy": (f"{rng.choice(['MED-B', 'GRP', 'POL'])}-{base}", "policy_group_number"),
        "patient_phone": (_phone(rng), "patient_phone"),
        "insured_phone": (_phone(rng), "insured_phone"),
        "ref_name": (f"Dr. {rng.choice(names)}", "referring_provider_name"),
        "ref_npi": (str(1400000000 + base), "referring_provider_npi"),
        "work_from": (_date_string(rng, 2024, 2026), "unable_work_from"),
        "work_to": (_date_string(rng, 2024, 2026), "unable_work_to"),
        "hosp_from": (_date_string(rng, 2024, 2026), "hospitalization_from"),
        "hosp_to": (_date_string(rng, 2024, 2026), "hospitalization_to"),
        "px_code": (rng.choice(PX[split_index]), "procedure_code"),
        "dx_code": (rng.choice(DX[split_index]), "diagnosis_code"),
    }


def generate(output, counts=(720, 120, 120), seed=271828, quiet=False):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty output directory.")
    output.mkdir(parents=True, exist_ok=True)
    families = list(PATTERNS)
    summaries, texts, profiles, template_ids = {}, {}, {}, {}
    for split_index, (split, count) in enumerate(zip(("train", "validation", "test"), counts)):
        rng = random.Random(seed + split_index)
        first, last = NAMES[split_index]
        profiles[split] = [f"{a} {b}" for a in first for b in last]
        rows, used, categories, scenarios, provenance = [], set(), Counter(), Counter(), []
        for i in range(count):
            family = families[i % len(families)]
            chosen = [family]
            if i % 5 == 0:
                extra = rng.choice([f for f in families if f != family])
                chosen.append(extra)
            v = values_for(split_index, i, rng, profiles[split])
            row_text, entities, ids = "", [], []
            for part in chosen:
                variants = PATTERNS[part][split_index]
                variant = rng.randrange(len(variants))
                text, spans = render(variants[variant], v)
                offset = len(row_text)
                if row_text:
                    row_text += " "
                    offset = len(row_text)
                row_text += text
                entities.extend({**e, "start": e["start"] + offset, "end": e["end"] + offset} for e in spans)
                ids.append(f"{split}:{part}:{variant}")
            if row_text in used:
                continue
            used.add(row_text)
            rows.append({"id": f"admin_{split}_{i:05d}", "text": row_text, "entities": entities})
            categories.update(e["category"] for e in entities)
            scenarios.update(chosen)
            provenance.append({"id": rows[-1]["id"], "template_ids": ids, "origin": "scripted_admin_synthetic"})
        path = output / f"ner_{split}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        (output / f"provenance_{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in provenance))
        validated = load_annotations(str(path))
        summaries[split] = {
            "records": len(validated),
            "category_mentions": dict(categories),
            "scenario_counts": dict(scenarios),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        texts[split] = {r["text"] for r in rows}
        template_ids[split] = {x for r in provenance for x in r["template_ids"]}
    for left, right in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        if texts[left] & texts[right]:
            raise ValueError("Text leakage between splits.")
        if set(profiles[left]) & set(profiles[right]):
            raise ValueError("Identity leakage between splits.")
        if template_ids[left] & template_ids[right]:
            raise ValueError("Template leakage between splits.")
    labels = make_labels(load_annotations(str(output / "ner_train.jsonl")))
    manifest = {
        "seed": seed,
        "splits": summaries,
        "identity_pools": profiles,
        "labels": labels,
        "scope": "Synthetic admin-span development corpus for a second NER head. Not a clinical accuracy claim.",
        "annotation_policy": [
            "Admin identifiers, phones, insurer details, referring providers, date ranges, and spoken billing codes are labeled.",
            "The original 13-label model is left unchanged; this set does not relabel clinical or patient-identity spans.",
            "Split-specific names, payers, and wording banks are disjoint.",
        ],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if not quiet:
        print(json.dumps(summaries, indent=2))
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/admin_ner")
    generate(parser.parse_args().output)
