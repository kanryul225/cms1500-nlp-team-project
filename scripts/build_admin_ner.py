"""Synthetic BIO data for CMS-1500 admin spans NER currently treats as O.

Templates vary by split. Values are inserted with tracked offsets. Utterances
mix conversational hedges, corrections, and unlabeled distractors rather than
slot-frame sentences. This is a development corpus, not clinical ground truth.
Phone numbers, member IDs, and insurer names are labeled here; they remain
unlabeled in the 13-label set.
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
# Placeholders with category None in values_for() are spoken but unlabeled.
PATTERNS = {
    "insurer": [
        [
            "Yeah so I'm covered through {payer_name} now. It's listed as {insurance_type} and the plan on the card is {plan_name}.",
            "I used to have {old_payer}, that's expired. Current insurer is {payer_name}, type {insurance_type}, plan {plan_name}.",
            "My name is {speaker_name}. I {complaint}. Insurance-wise I'm with {payer_name}; it's a {insurance_type} called {plan_name}.",
            "Don't bill {old_payer}. The payer is {payer_name}. Insurance type is {insurance_type}. Plan name {plan_name}.",
            "Uh the card says {payer_name} I think? Type of insurance {insurance_type}, and they call the plan {plan_name}.",
        ],
        [
            "The insurance company showing on my card is {payer_name}. Not {old_payer}. It's {insurance_type}, plan {plan_name}.",
            "{payer_name} is who I actually have. Type of insurance: {insurance_type}. Plan: {plan_name}. Someone wrote {old_payer} by mistake.",
            "I {complaint} last week. Coverage is {payer_name}; they classify it as {insurance_type} under {plan_name}.",
            "Please ignore {old_payer} in the chart. Active coverage is {payer_name}, {insurance_type}, {plan_name}.",
            "I'm pretty sure it's {payer_name}... wait yes. Insurance type {insurance_type}. Benefit plan {plan_name}.",
        ],
        [
            "For the payer, use {payer_name}, not {old_payer}. Insurance type reads {insurance_type}. The benefit plan is {plan_name}.",
            "Coverage is through {payer_name}; type of insurance {insurance_type}; plan name {plan_name}. {old_payer} was last year.",
            "I {complaint}. Staff asked about insurance: {payer_name}, {insurance_type}, plan {plan_name}.",
            "Box 1 should not say {old_payer}. Payer {payer_name}, type {insurance_type}, plan {plan_name}.",
            "They keep asking the insurer. It's {payer_name}. {insurance_type}. {plan_name} is the plan name.",
        ],
    ],
    "payer_address": [
        [
            "Mail the claim to {payer_address} in {payer_city}, {payer_state} {payer_zip}. Not my house at {old_street}.",
            "The insurer street is {payer_address}, city {payer_city}, state {payer_state}, postal code {payer_zip}. I {complaint}.",
            "Claims go to {payer_address}, {payer_city}, {payer_state} {payer_zip}. Someone put {old_street} as the payer address, that's wrong.",
            "Uh insurance mailing address {payer_address}. City {payer_city}. State {payer_state}. ZIP {payer_zip}.",
            "Don't send this to {clinic}. The carrier address is {payer_address}, {payer_city}, {payer_state} {payer_zip}.",
        ],
        [
            "Insurance company address is {payer_address} in {payer_city}, {payer_state} {payer_zip}. My old street {old_street} is unrelated.",
            "Mail the claim to {payer_address} in {payer_city}, {payer_state} {payer_zip}, not {clinic}.",
            "Payer location: {payer_address}, {payer_city}, {payer_state}, ZIP {payer_zip}. I already {complaint}.",
            "They listed {old_street} by accident. Correct payer address {payer_address}, {payer_city}, {payer_state} {payer_zip}.",
            "The carrier sits at {payer_address}; city {payer_city}; state {payer_state}; zip {payer_zip}.",
        ],
        [
            "Payer address is {payer_address}; payer city {payer_city}; payer state {payer_state}; payer zip {payer_zip}. Skip {old_street}.",
            "The carrier location is {payer_address}, {payer_city}, {payer_state}, ZIP {payer_zip}. {clinic} is where I was seen.",
            "Please copy {payer_address} / {payer_city} / {payer_state} / {payer_zip} onto the payer lines, not {old_street}.",
            "Claims mailing: {payer_address} in {payer_city}, {payer_state} {payer_zip}. I {complaint} yesterday.",
            "Box 33-style payer street {payer_address}, city {payer_city}, {payer_state} {payer_zip}.",
        ],
    ],
    "insured": [
        [
            "The policyholder is {insured_name}, {insured_sex}, born {insured_birth}. I go by {speaker_name}.",
            "Insured name is {insured_name}. Sex {insured_sex}. DOB {insured_birth}. Don't use {wrong_date}, that was a typo.",
            "I'm {speaker_name} and I {complaint}. The insured on the card is {insured_name}, {insured_sex}, birthday {insured_birth}.",
            "Wait, not me — the subscriber is {insured_name}. Insured sex {insured_sex}. Insured date of birth {insured_birth}.",
            "Record {insured_name} as the insured, {insured_sex}, born {insured_birth}. Appointment date {appointment_date} is not the DOB.",
        ],
        [
            "Policyholder name is {insured_name}. Insured gender is {insured_sex}. Insured DOB is {insured_birth}. I'm {speaker_name}.",
            "Record the insured as {insured_name}, insured sex {insured_sex}, insured birth date {insured_birth}. {wrong_date} is wrong.",
            "I {complaint}. The cardholder is {insured_name}; sex {insured_sex}; birth date {insured_birth}.",
            "My parent {insured_name} is the insured, {insured_sex}, born {insured_birth}. Do not list {speaker_name} in box 4.",
            "Subscriber {insured_name}, {insured_sex}, DOB {insured_birth}. Visit date {appointment_date} stays off the birth field.",
        ],
        [
            "For Box 4 the insured name is {insured_name}. Insured sex: {insured_sex}. Insured birthday: {insured_birth}. I'm just {speaker_name}.",
            "The subscriber is {insured_name}; insured sex {insured_sex}; insured date of birth {insured_birth}. Ignore {wrong_date}.",
            "I {complaint}. Insured party {insured_name}, {insured_sex}, born {insured_birth}.",
            "Don't put {speaker_name} as the insured. Use {insured_name}, sex {insured_sex}, DOB {insured_birth}.",
            "Insured {insured_name} / {insured_sex} / {insured_birth}. {appointment_date} is the visit, not the birthday.",
        ],
    ],
    "insured_address": [
        [
            "The insured lives at {insured_address} in {insured_city}, {insured_state} {insured_zip}. I used to live at {old_street}.",
            "Policyholder street {insured_address}, city {insured_city}, state {insured_state}, ZIP {insured_zip}. I {complaint}.",
            "Don't mail the insured at {old_street}. Current address is {insured_address}, {insured_city}, {insured_state} {insured_zip}.",
            "Uh insured address {insured_address}. City {insured_city}. State {insured_state}. Zip {insured_zip}. Not {clinic}.",
            "Box 7 should read {insured_address}, {insured_city}, {insured_state} {insured_zip}. {speaker_name} stays with me sometimes.",
        ],
        [
            "Policyholder lives at {insured_address}, {insured_city}, {insured_state}, ZIP {insured_zip}. Old place was {old_street}.",
            "Insured's address is {insured_address} in {insured_city}, {insured_state} {insured_zip}. I already {complaint}.",
            "Please replace {old_street} with {insured_address}, {insured_city}, {insured_state} {insured_zip}.",
            "The subscriber residence is {insured_address}; {insured_city}; {insured_state}; {insured_zip}. {clinic} is the office.",
            "Insured mailing: {insured_address}, {insured_city}, {insured_state} {insured_zip}. I'm {speaker_name}.",
        ],
        [
            "Box 7 street is {insured_address}; insured city {insured_city}; insured state {insured_state}; insured zip {insured_zip}. Not {old_street}.",
            "The insured residence is {insured_address} / {insured_city} / {insured_state} / {insured_zip}. I {complaint}.",
            "Current home for the insured: {insured_address} in {insured_city}, {insured_state} {insured_zip}. {clinic} is unrelated.",
            "They still have {old_street} on file. Correct insured address {insured_address}, {insured_city}, {insured_state} {insured_zip}.",
            "Subscriber address {insured_address}, {insured_city}, {insured_state} {insured_zip}. Patient speaking is {speaker_name}.",
        ],
    ],
    "ids": [
        [
            "My member ID is {insured_id} and the group number is {policy}. The old card {wrong_id} is dead.",
            "Insurer ID is {insured_id}. Policy number is {policy}. Don't use {old_policy}.",
            "I {complaint}. On the card: ID {insured_id}, group {policy}. Quote was {money}, that's not an ID.",
            "Wait, not {wrong_id}. The ID on my insurance card is {insured_id}. Group {policy}.",
            "Member {insured_id}, group {policy}. Apartment numbers and {money} are not the policy.",
        ],
        [
            "The ID on my insurance card is {insured_id}. Policy number is {policy}. {wrong_id} was cancelled.",
            "Insurance number is {insured_id}. Group number is {policy}. Not {old_policy}.",
            "I {complaint}. Card identifier {insured_id}; policy {policy}. They mentioned {money} as an estimate only.",
            "Please drop {wrong_id}. Current member ID {insured_id}, group {policy}.",
            "Membership {insured_id} / {policy}. My name is {speaker_name}, which is not an ID.",
        ],
        [
            "Insured ID reads {insured_id}. The policy/group number is {policy}. Ignore {wrong_id}.",
            "Card identifier {insured_id}; policy {policy}. {old_policy} is the prior group.",
            "I {complaint}. Use {insured_id} and {policy}. The {money} copay is not a member number.",
            "Someone typed {wrong_id}. Correct insured ID {insured_id}, group {policy}.",
            "ID {insured_id}, group {policy}. NPI {unused_npi} belongs to a doctor, not the card.",
        ],
    ],
    "phones": [
        [
            "Call me at {patient_phone}. The insured phone number is {insured_phone}. Not {wrong_phone}, that's work.",
            "My phone number is {patient_phone}. Insurance telephone is {insured_phone}. I {complaint}.",
            "Patient phone {patient_phone}. Subscriber phone {insured_phone}. Don't dial {clinic}.",
            "Uh reach me at {patient_phone}; the number on the insurance card is {insured_phone}. {wrong_phone} is old.",
            "Contact the patient at {patient_phone}. Insured telephone {insured_phone}. {money} is the copay, not a phone.",
        ],
        [
            "My cell is {patient_phone}. Insurance phone is {insured_phone}. {wrong_phone} is my sister.",
            "Call me at {patient_phone}. Insurer telephone is {insured_phone}. I already {complaint}.",
            "Patient telephone {patient_phone}; insured telephone {insured_phone}. Skip {wrong_phone}.",
            "The number to reach me is {patient_phone}. Card phone {insured_phone}. {clinic} has a different line.",
            "Use {patient_phone} for the patient and {insured_phone} for the insured. {money} is not a callback number.",
        ],
        [
            "Patient telephone number is {patient_phone}. Insured telephone is {insured_phone}. {wrong_phone} is disconnected.",
            "Contact the patient at {patient_phone}; the insurance phone is {insured_phone}. I {complaint}.",
            "My callback is {patient_phone}. Policyholder phone {insured_phone}. Not {wrong_phone}.",
            "Box 5 phone {patient_phone}. Box 7 phone {insured_phone}. {clinic} should not be copied there.",
            "Patient {patient_phone} / insured {insured_phone}. Appointment {appointment_date} is not a phone number.",
        ],
    ],
    "referring": [
        [
            "We were sent by {ref_name}. The referring provider NPI is {ref_npi}. Not {unused_npi}.",
            "The referring provider is {ref_name}, NPI {ref_npi}. I {complaint}.",
            "Ordering physician {ref_name}. Ordering provider NPI {ref_npi}. I'm {speaker_name}.",
            "Don't list {clinic} as the referring doctor. Use {ref_name}, NPI {ref_npi}.",
            "Uh referred by {ref_name}. Referring NPI {ref_npi}. Member ID {wrong_id} is not an NPI.",
        ],
        [
            "Referring doctor name is {ref_name}. Referring NPI is {ref_npi}. {unused_npi} is someone else.",
            "The supervising provider is {ref_name}. Supervising physician NPI is {ref_npi}. I {complaint}.",
            "Sent over by {ref_name}, NPI {ref_npi}. Patient speaking is {speaker_name}.",
            "The referring clinician is {ref_name} with NPI {ref_npi}, not the front desk at {clinic}.",
            "Use {ref_name} / {ref_npi}. {wrong_id} is a member ID, not the referring NPI.",
        ],
        [
            "Ordering provider name is {ref_name}, and the ordering provider NPI is {ref_npi}. Ignore {unused_npi}.",
            "We were sent by {ref_name}. The referring provider NPI is {ref_npi}. I {complaint}.",
            "Referral from {ref_name} (NPI {ref_npi}). I am {speaker_name}.",
            "Box 17 should be {ref_name}, NPI {ref_npi}. {clinic} is the site of service.",
            "Referring {ref_name}; NPI {ref_npi}. Do not paste {wrong_id} into the NPI box.",
        ],
    ],
    "work_dates": [
        [
            "I was unable to work from {work_from} to {work_to}. Birthday {wrong_date} is unrelated.",
            "I was off work from {work_from} through {work_to}. I {complaint}.",
            "Out of work {work_from} until {work_to}. Not {appointment_date}, that's the visit.",
            "Uh disability dates: {work_from} to {work_to}. I still went to {clinic} once.",
            "Unable to work {work_from}–{work_to}. {speaker_name} kept working, that isn't me.",
        ],
        [
            "I was out of work from {work_from} until {work_to}. Ignore {wrong_date}.",
            "Unable to work from {work_from} to {work_to}. I already {complaint}.",
            "Off work {work_from} through {work_to}. Appointment {appointment_date} is separate.",
            "Work restriction {work_from} to {work_to}. {clinic} asked me to document it.",
            "I couldn't work {work_from} through {work_to}. {speaker_name} covered my shifts.",
        ],
        [
            "I could not work from {work_from} to {work_to}. {wrong_date} was a chart error.",
            "Off work {work_from} through {work_to}. I {complaint}.",
            "Unable to work {work_from} until {work_to}, which is not the same as {appointment_date}.",
            "Box 16: {work_from} to {work_to}. {clinic} is just where I was seen.",
            "Missed work {work_from}–{work_to}. Don't use {speaker_name}'s time-off dates.",
        ],
    ],
    "hospital": [
        [
            "I was hospitalized from {hosp_from} to {hosp_to}. Not {wrong_date}.",
            "I was admitted to the hospital from {hosp_from} through {hosp_to}. I {complaint}.",
            "Hospital stay {hosp_from} until {hosp_to}. Visit date {appointment_date} is outpatient.",
            "Uh admitted {hosp_from} to {hosp_to} at {clinic}, but those dates are the stay.",
            "Hospitalized {hosp_from}–{hosp_to}. {speaker_name} visited me; they were not admitted.",
        ],
        [
            "Hospitalization from {hosp_from} to {hosp_to}. Ignore {wrong_date}.",
            "I was admitted on {hosp_from} until {hosp_to}. I already {complaint}.",
            "Inpatient {hosp_from} through {hosp_to}, separate from {appointment_date}.",
            "Stay at {clinic}: {hosp_from} to {hosp_to}. Those are the hospitalization dates.",
            "Admitted {hosp_from}–{hosp_to}. Do not list {speaker_name}'s visit as the stay.",
        ],
        [
            "The hospital stay was from {hosp_from} to {hosp_to}. {wrong_date} is my birthday, not the stay.",
            "Hospitalized {hosp_from} through {hosp_to}. I {complaint}.",
            "Inpatient from {hosp_from} until {hosp_to}. {appointment_date} is a follow-up.",
            "Box 18 {hosp_from} to {hosp_to}. {clinic} is the facility name only.",
            "Hospital dates {hosp_from}–{hosp_to}. {speaker_name} was the visitor, not the patient stay.",
        ],
    ],
    "codes": [
        [
            "We billed procedure code {px_code} with diagnosis code {dx_code}. Not a copay of {money}.",
            "The procedure code is {px_code}. The diagnosis code is {dx_code}. I {complaint}.",
            "They said CPT {px_code} and ICD {dx_code}. Member {wrong_id} is not a billing code.",
            "Uh HCPCS {px_code} was used. ICD-10 {dx_code} was entered. NPI {unused_npi} stays in the provider box.",
            "Documented procedure code {px_code}. Documented diagnosis code {dx_code}. {appointment_date} is the service date, not a code.",
        ],
        [
            "The CPT/HCPCS code is {px_code}. The ICD code is {dx_code}. {money} is the estimate.",
            "Documented procedure code {px_code}. Documented diagnosis code {dx_code}. I {complaint}.",
            "Billing {px_code} for the service; diagnosis {dx_code}. Don't put {wrong_id} in 24D.",
            "Procedure {px_code} / diagnosis {dx_code}. Referring NPI {unused_npi} is not a CPT.",
            "They coded {px_code} and {dx_code} after the visit on {appointment_date}.",
        ],
        [
            "HCPCS {px_code} was used. ICD-10 {dx_code} was entered. Ignore {money}.",
            "Billing code {px_code} for the service; diagnosis code {dx_code}. I {complaint}.",
            "Enter {px_code} as the procedure and {dx_code} as the diagnosis, not {wrong_id}.",
            "CPT {px_code}, ICD {dx_code}. {unused_npi} remains the NPI.",
            "Spoken codes: procedure {px_code}, diagnosis {dx_code}. {clinic} is the site, not a code.",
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
CLINICS = ["Harbor Clinic", "Westside Medical", "Riverside Hospital", "Cedar Family Practice"]
COMPLAINTS = [
    "sprained my ankle",
    "have a cough and fever",
    "hurt my right knee",
    "need a follow-up after surgery",
    "came in for a checkup",
]
PX = [["E0114", "G0008", "99213", "97110"], ["G0009", "A0429", "99223", "93000"], ["E0601", "G0438", "99214", "36415"]]
DX = [["S93.402A", "Z23", "J18.9", "M25.561"], ["J45.909", "R05.9", "M25.562", "R51.9"], ["I10", "E11.9", "S93.401A", "K21.9"]]


def _date_string(rng, start=1950, end=2005):
    formats = ["%Y-%m-%d", "%m/%d/%Y", "%B %d, %Y", "%b %d, %Y", "%d %B %Y"]
    value = date(rng.randint(start, end), rng.randint(1, 12), rng.randint(1, 28))
    return value.strftime(rng.choice(formats)).replace(" 0", " ")


def _phone(rng):
    area = rng.choice([401, 617, 800, 212, 415, 919, 305, 702, 312, 206])
    exchange = rng.randint(200, 998)
    rest = rng.randint(1000, 9999)
    style = rng.randrange(4)
    if style == 0:
        return f"({area}) {exchange}-{rest}"
    if style == 1:
        return f"{area}-{exchange}-{rest}"
    if style == 2:
        return f"{area}.{exchange}.{rest}"
    return f"{area}{exchange}{rest}"


def _other(rng, options, current):
    choices = [item for item in options if item != current]
    return rng.choice(choices or options)


def values_for(split_index, i, rng, names):
    state_name, state_code = rng.choice(list(STATES.items()))
    insured_state_name, insured_state_code = rng.choice(list(STATES.items()))
    base = split_index * 20000 + i + 21
    payers = PAYERS[split_index]
    payer = rng.choice(payers)
    insured = rng.choice(names)
    speaker = _other(rng, names, insured)
    insured_id = f"{rng.choice(['1EG', 'BCBS', 'HP', 'MEM', 'UHC', 'W'])}{base:05d}"
    policy = f"{rng.choice(['MED-B', 'GRP', 'POL', 'HMO'])}-{base}"
    return {
        "payer_name": (payer, "payer_name"),
        "old_payer": (_other(rng, payers, payer), None),
        "insurance_type": (rng.choice(TYPES[split_index]), "insurance_type"),
        "plan_name": (rng.choice(PLANS[split_index]), "plan_name"),
        "payer_address": (f"{base} {rng.choice(STREETS)}", "payer_address"),
        "payer_city": (rng.choice(CITIES[split_index]), "payer_city"),
        "payer_state": (state_name.title() if i % 2 else state_code, "payer_state"),
        "payer_zip": (f"{rng.randint(1000, 99999):05d}", "payer_zip"),
        "insured_name": (insured, "insured_name"),
        "speaker_name": (speaker, None),
        "insured_sex": (rng.choice(["female", "male", "F", "M"]), "insured_sex"),
        "insured_birth": (_date_string(rng), "insured_birth_date"),
        "wrong_date": (_date_string(rng), None),
        "appointment_date": (_date_string(rng, 2024, 2026), None),
        "insured_address": (f"{base + 3} {rng.choice(STREETS)}", "insured_address"),
        "old_street": (f"{base + 9} {rng.choice(STREETS)}", None),
        "insured_city": (rng.choice(CITIES[split_index]), "insured_city"),
        "insured_state": (insured_state_name.title() if i % 3 else insured_state_code, "insured_state"),
        "insured_zip": (f"{rng.randint(1000, 99999):05d}", "insured_zip"),
        "insured_id": (insured_id, "insured_id"),
        "wrong_id": (f"{rng.choice(['OLD', 'XX', 'TMP'])}{base:05d}", None),
        "policy": (policy, "policy_group_number"),
        "old_policy": (f"{rng.choice(['OLD', 'EXP'])}-{base}", None),
        "patient_phone": (_phone(rng), "patient_phone"),
        "insured_phone": (_phone(rng), "insured_phone"),
        "wrong_phone": (_phone(rng), None),
        "ref_name": (f"Dr. {rng.choice(names)}", "referring_provider_name"),
        "ref_npi": (str(1400000000 + base), "referring_provider_npi"),
        "unused_npi": (str(1500000000 + base), None),
        "work_from": (_date_string(rng, 2024, 2026), "unable_work_from"),
        "work_to": (_date_string(rng, 2024, 2026), "unable_work_to"),
        "hosp_from": (_date_string(rng, 2024, 2026), "hospitalization_from"),
        "hosp_to": (_date_string(rng, 2024, 2026), "hospitalization_to"),
        "px_code": (rng.choice(PX[split_index]), "procedure_code"),
        "dx_code": (rng.choice(DX[split_index]), "diagnosis_code"),
        "money": (f"${rng.randint(15, 900)}.{rng.randint(0, 99):02d}", None),
        "complaint": (rng.choice(COMPLAINTS), None),
        "clinic": (rng.choice(CLINICS), None),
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
            extras = [item for item in families if item != family]
            if i % 3 == 0:
                chosen.append(rng.choice(extras))
            if i % 7 == 0:
                chosen.extend(rng.sample([item for item in extras if item not in chosen], k=min(2, len(extras))))
            if family != "codes" and i % 11 == 0 and "codes" not in chosen:
                chosen.append("codes")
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
            "Utterances include conversational hedges, corrections, mixed clinical asides, and unlabeled distractors.",
        ],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if not quiet:
        print(json.dumps(summaries, indent=2))
    return manifest


def _prefix_split(source, split, prefix):
    rows = []
    for record in load_annotations(str(Path(source) / f"ner_{split}.jsonl")):
        rows.append({**record, "id": f"{prefix}{record['id']}"})
    return rows


def combine(original, conversational, output, quiet=False):
    """Join original train/val with conversational train/val; keep both tests held out."""
    original = Path(original)
    conversational = Path(conversational)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    train = _prefix_split(original, "train", "slot_") + _prefix_split(conversational, "train", "conv_")
    validation = _prefix_split(original, "validation", "slot_") + _prefix_split(conversational, "validation", "conv_")
    original_test = _prefix_split(original, "test", "slot_")
    conversational_test = _prefix_split(conversational, "test", "conv_")
    groups = {
        "train": train,
        "validation": validation,
        "test": conversational_test,
        "test_original": original_test,
    }
    texts = {name: {row["text"] for row in rows} for name, rows in groups.items()}
    ids = {name: {row["id"] for row in rows} for name, rows in groups.items()}
    for left, right in [
        ("train", "validation"),
        ("train", "test"),
        ("train", "test_original"),
        ("validation", "test"),
        ("validation", "test_original"),
        ("test", "test_original"),
    ]:
        if texts[left] & texts[right]:
            raise ValueError(f"Text leakage between {left} and {right}.")
        if ids[left] & ids[right]:
            raise ValueError(f"ID leakage between {left} and {right}.")
    for name, rows in groups.items():
        (output / f"ner_{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    labels = make_labels(train)
    manifest = {
        "original": str(original),
        "conversational": str(conversational),
        "splits": {name: {"records": len(rows)} for name, rows in groups.items()},
        "labels": labels,
        "scope": "Combined slot-frame and conversational admin-span training, matching robust-v2: original train/val are kept, both tests stay held out.",
        "annotation_policy": [
            "Training and validation concatenate original synthetic admin records with conversational records.",
            "ner_test.jsonl is the conversational held-out set; ner_test_original.jsonl is the original held-out set.",
            "Neither test split is used for training or model selection.",
        ],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if not quiet:
        print(json.dumps(manifest["splits"], indent=2))
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=None, help="Conversational corpus directory, or combined corpus when combining")
    parser.add_argument("--combine-original", help="Original slot-frame admin_ner directory")
    parser.add_argument("--combine-conversational", help="Conversational admin_ner directory")
    args = parser.parse_args()
    if args.combine_original or args.combine_conversational:
        if not args.combine_original or not args.combine_conversational:
            parser.error("--combine-original and --combine-conversational must be set together.")
        combine(args.combine_original, args.combine_conversational, args.output or "data/bert-admin-ner")
    else:
        generate(args.output or "data/admin_ner")
