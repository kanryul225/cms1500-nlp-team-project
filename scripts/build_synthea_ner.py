"""Reproducible synthetic dialogue/span data from a downloaded Synthea CSV ZIP.

This creates a template-derived development corpus, not recorded conversations
or independently reviewed clinical ground truth. No inference API is used.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import re
import string
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from claim_app.ner_data import load_annotations, make_labels

SOURCE_URL = 'https://synthetichealth.github.io/synthea-sample-data/downloads/latest/synthea_sample_data_csv_latest.zip'
SOURCE_DOI = 'https://doi.org/10.1093/jamia/ocx079'
SPLITS = ('train', 'validation', 'test')

# Every complete sentence pattern is assigned to just one split. Values are
# inserted with tracked offsets; substring searching is not used for labeling.
BANKS = {
 'name': [
  ['My name is {name}.', 'Please register me as {name}.', 'I go by {name}.', 'The name for my record is {name}.', 'You can call me {name}.'],
  ['For identification, I am {name}.', 'My full name reads {name}.', 'I introduce myself as {name}.', 'The patient speaking is {name}.', 'Write {name} in the name field.'],
  ['{name} is how my name appears on my documents.', 'When you look me up, search for {name}.', 'I spell out my full name as {name}.', 'At this visit, the patient is {name}.', 'My personal details list the name {name}.'],
 ],
 'demographics': [
  ['My birth date is {birth}, and my recorded sex is {sex}.', 'I was born on {birth}. The chart lists my sex as {sex}.', 'Please use {birth} for my date of birth and {sex} for sex.', 'The birth date in my file is {birth}; my sex is listed as {sex}.'],
  ['For the demographics, put my birthday as {birth} and sex as {sex}.', 'My details show a birth date of {birth} and a sex of {sex}.', 'I can confirm my date of birth: {birth}; the sex entry is {sex}.', 'The date on my birth record is {birth}, with sex recorded as {sex}.'],
  ['You can verify me with my birthday, {birth}, and the recorded sex, {sex}.', 'Regarding demographics: born {birth}; sex on record {sex}.', 'On the registration page, my birth date reads {birth} and sex reads {sex}.', 'For your identity check, the birth date should read {birth}; sex should read {sex}.'],
 ],
 'address': [
  ['I live at {address}, {city}, {state}, {zip}.', 'My mailing address is {address}; the city is {city}, state {state}, ZIP {zip}.', 'Send mail to {address} in {city}, {state}, {zip}.', 'My residence is {address}, in {city}, {state}; postal code {zip}.'],
  ['The address to use is {address}. That is in {city}, {state}, with ZIP {zip}.', 'For correspondence, use street {address}, city {city}, state {state}, postal code {zip}.', 'I am located at {address}; locality {city}, state {state}, ZIP code {zip}.', 'My home details read {address} / {city} / {state} / {zip}.'],
  ['Please update the location in my record to {address}, {city}, {state}, ZIP {zip}.', 'My street entry should be {address}; my city entry {city}; my state {state}; and my ZIP {zip}.', 'The place I call home is {address}, within {city}, {state}; the postal number is {zip}.', 'For the residence check, it is {address} in {city}; {state} is the state and {zip} the ZIP code.'],
 ],
 'date': [
  ['The date of this visit is {date}.', 'We are documenting services on {date}.', 'Your appointment today is dated {date}.', 'The service date is {date}.'],
  ['This encounter took place on {date}.', 'I will record {date} as the day of this visit.', 'The calendar date for these services is {date}.', 'We have {date} entered for this appointment.'],
  ['For the visit being discussed, the recorded date reads {date}.', 'These services belong to the encounter dated {date}.', 'Please associate today\'s visit record with {date}.', 'The day shown for this clinical encounter is {date}.'],
 ],
 'diagnosis': [
  ['The documented diagnosis is {diagnosis}.', 'Your encounter record lists {diagnosis}.', 'We recorded a diagnosis of {diagnosis} at this visit.', 'The diagnosis entered for this encounter was {diagnosis}.'],
  ['In this visit\'s assessment, the diagnosis reads {diagnosis}.', 'The clinical record for this encounter identifies {diagnosis}.', 'For this appointment, {diagnosis} is the recorded diagnosis.', 'The condition documented at this encounter is {diagnosis}.'],
  ['Looking at the encounter documentation, I find {diagnosis} recorded as the diagnosis.', 'The assessment associated with this visit names {diagnosis}.', 'What was entered in the diagnosis portion of this visit is {diagnosis}.', 'This encounter carries a documented diagnosis of {diagnosis}.'],
 ],
 'procedure': [
  ['We performed {procedure} during this visit.', 'The completed service was {procedure}.', 'This visit included {procedure}.', 'The procedure recorded for the encounter is {procedure}.'],
  ['According to the visit record, {procedure} was carried out.', 'The service completed at this encounter is listed as {procedure}.', 'Our encounter notes show that we provided {procedure}.', 'The documented intervention for this visit was {procedure}.'],
  ['Under services provided for this encounter, the entry reads {procedure}.', 'I can see {procedure} in the list of procedures completed at this visit.', 'For the procedure section of this encounter, we documented {procedure}.', 'The care delivered at this recorded visit included {procedure}.'],
 ],
 'facility': [
  ['This service was delivered at {facility}.', 'The facility for this visit is {facility}.', 'We saw you at {facility}.', 'The recorded service location is {facility}.'],
  ['The name of the service facility reads {facility}.', 'Our visit record identifies the facility as {facility}.', 'The encounter location was entered as {facility}.', 'These services were provided within {facility}.'],
  ['For the facility details attached to this encounter, use {facility}.', 'The place where the recorded services occurred is named {facility}.', 'In the location portion of the encounter, the facility is {facility}.', 'The service-site name associated with this visit is {facility}.'],
 ],
 'npi': [
  ['The rendering clinician\'s NPI is {npi}.', 'The clinician who provided this service has NPI {npi}.', 'The rendering provider identifier is NPI {npi}.', 'For the clinician performing the service, we recorded NPI {npi}.'],
  ['The NPI listed for the rendering clinician reads {npi}.', 'For the provider who delivered this service, the NPI entry is {npi}.', 'We identify the rendering clinician by NPI {npi}.', 'The service provider\'s NPI was documented as {npi}.'],
  ['In the rendering-clinician details, the national provider identifier is {npi}.', 'The clinician associated with delivery of this service is recorded under NPI {npi}.', 'The NPI associated with the rendering provider on this encounter is {npi}.', 'For rendering-provider identification, the recorded NPI value reads {npi}.'],
 ],
 'symptom': [
  ['I have {symptom}.', 'I am experiencing {symptom}.', 'My main complaint is {symptom}.', 'I noticed {symptom} recently.'],
  ['The symptom bothering me is {symptom}.', 'I came in because of {symptom}.', 'I want to discuss the {symptom} I have been having.', 'I have been troubled by {symptom}.'],
  ['What brought me here was an episode of {symptom}.', 'The problem I would like assessed is {symptom}.', 'I would describe my current complaint as {symptom}.', 'The reason I sought help was {symptom}.'],
 ],
 'negated': [
  ['I do not have {symptom}.', 'I have no {symptom}.', 'I deny having {symptom}.', 'I am not experiencing {symptom}.'],
  ['There has been no {symptom}.', 'I have not noticed any {symptom}.', 'No {symptom} is present.', 'I cannot report any {symptom}.'],
  ['As for {symptom}, I have had none.', 'My answer about {symptom} is no.', 'It would be incorrect to say I currently have {symptom}.', 'The symptom {symptom} has not occurred.'],
 ],
 'uncertain': [
  ['I suspect {diagnosis}.', 'This could be {diagnosis}.', 'We are considering {diagnosis}.', 'A possible diagnosis is {diagnosis}.'],
  ['We have not confirmed whether this is {diagnosis}.', 'I am unsure if {diagnosis} explains this.', 'The diagnosis may turn out to be {diagnosis}.', 'One possibility under consideration is {diagnosis}.'],
  ['It remains uncertain whether the condition is {diagnosis}.', 'Further assessment is needed before confirming {diagnosis}.', 'At this stage, {diagnosis} is only a tentative explanation.', 'We cannot yet establish a firm diagnosis of {diagnosis}.'],
 ],
 'historical': [
  ['I had {diagnosis} years ago.', 'There is a past history of {diagnosis}.', 'I previously had {diagnosis}.', 'I had {diagnosis} as a child.'],
  ['My earlier medical history includes {diagnosis}.', 'In the past I was diagnosed with {diagnosis}.', 'I recall an old diagnosis of {diagnosis}.', 'I used to have {diagnosis}.'],
  ['The condition {diagnosis} belongs to my medical history rather than a new complaint.', 'Long before this appointment, I was treated for {diagnosis}.', 'An earlier episode in my history was {diagnosis}.', 'Back in childhood, the diagnosis I received was {diagnosis}.'],
 ],
 'planned': [
  ['We plan to arrange {procedure}.', 'We may perform {procedure} next week.', 'I will order {procedure} tomorrow.', 'We are scheduling {procedure}.'],
  ['The next step could be {procedure}; it has not happened yet.', 'I recommend booking {procedure} for a later date.', 'Our future plan includes {procedure}.', 'We intend to arrange {procedure} after this visit.'],
  ['Nothing has been done yet; the proposed intervention is {procedure}.', 'A later appointment would be needed for {procedure}.', 'What I am proposing for the future is {procedure}.', 'Before proceeding with {procedure}, we still need to schedule it.'],
 ],
 'family': [
  ['My mother has {diagnosis}.', 'My father was diagnosed with {diagnosis}.', 'My brother has {diagnosis}.', 'My sister has {diagnosis}.'],
  ['The family member with {diagnosis} is my father.', 'It is my mother who has {diagnosis}.', 'My sister\'s diagnosis is {diagnosis}.', 'My brother\'s medical history includes {diagnosis}.'],
  ['When I mention {diagnosis}, I am referring to my mother.', 'Within my family, my father is the one diagnosed with {diagnosis}.', 'The diagnosis {diagnosis} concerns my sister, not me.', 'The relative affected by {diagnosis} is my brother.'],
 ],
 'mixed': [
  ['I have {symptom}, but I do not have {negative}.', 'I noticed {symptom}; I deny {negative}.', 'I am having {symptom}, but no {negative}.', 'My complaint is {symptom}; {negative} is not present.'],
  ['The symptom I have is {symptom}, whereas I have not had {negative}.', 'I report {symptom}. My answer for {negative} is no.', 'I am troubled by {symptom}, but there has been no {negative}.', '{symptom} is present. I cannot report any {negative}.'],
  ['Although I have had {symptom}, it would be incorrect to report {negative}.', 'Please record {symptom} as present and {negative} as absent.', 'What I have experienced is {symptom}; what I have not experienced is {negative}.', 'Regarding {symptom}, yes. Regarding {negative}, no.'],
 ],
 'repeated': [
  ['My father has {diagnosis}. I do not have {diagnosis}.', 'My mother has {diagnosis}, but I do not have {diagnosis}.', 'My brother was diagnosed with {diagnosis}. I deny {diagnosis}.', 'My sister has {diagnosis}; I have no {diagnosis}.'],
  ['The family member with {diagnosis} is my mother. No {diagnosis} is present in me.', 'My father\'s diagnosis is {diagnosis}; I have not been diagnosed with {diagnosis}.', 'It is my sister who has {diagnosis}. My answer about having {diagnosis} is no.', 'My brother has {diagnosis}. I cannot report any {diagnosis} myself.'],
  ['When I mention {diagnosis}, I mean my father. For myself, {diagnosis} has never been diagnosed.', 'Within my family, my mother has {diagnosis}; for me, the answer about {diagnosis} is no.', 'The diagnosis {diagnosis} concerns my brother. It would be incorrect to diagnose me with {diagnosis}.', 'My sister is the one affected by {diagnosis}; I have remained free of {diagnosis}.'],
 ],
 'missing': [
  ['I do not have my insurance number with me.', 'I cannot provide my policy number today.', 'My insurance card is unavailable.', 'I do not remember the insurance identifier.'],
  ['The insurance details will need to be added later.', 'I cannot confirm the policy information at this visit.', 'My insurance paperwork is not here.', 'I have not brought the insurance card.'],
  ['Please leave the insurance number empty until I can check my documents.', 'The policy identifier is something I will supply separately.', 'I have no insurance document available to read the number from.', 'I need to look up the insurance identifier before giving it to you.'],
 ],
}
SYMPTOMS = ['cough', 'fever', 'headache', 'fatigue', 'nausea', 'dizziness', 'back pain', 'chest pain',
            'sore throat', 'rash', 'shortness of breath', 'abdominal pain', 'joint pain', 'wheezing',
            'ear pain', 'chills', 'vomiting', 'diarrhea', 'nasal congestion', 'muscle pain',
            'itching', 'blurred vision', 'swelling', 'loss of appetite']
FAMILY_CONDITIONS = ['asthma', 'diabetes', 'hypertension', 'migraine', 'eczema', 'arthritis', 'anemia', 'heart disease']
SCENARIOS = ['visit', 'demographics', 'address', 'uncertain', 'negative_symptom', 'family',
             'history', 'planned', 'mixed_symptoms', 'repeated_condition', 'provider', 'missing', 'no_entities']


def read_csv(archive, table):
    candidates = [n for n in archive.namelist() if n == table + '.csv' or n.endswith('/' + table + '.csv')]
    if len(candidates) != 1:
        raise ValueError(f'Expected exactly one {table}.csv in source archive.')
    with archive.open(candidates[0]) as stream:
        return list(csv.DictReader(io.TextIOWrapper(stream, encoding='utf-8-sig')))


def clean_name(value):
    return re.sub(r'\s+', ' ', re.sub(r'\d+', '', value)).strip()


def clean_term(value):
    return re.sub(r'\s*\((?:disorder|procedure|regime/therapy)\)\s*$', '', value).strip()


def render(pattern, values):
    text = ''
    entities = []
    for literal, key, spec, conversion in string.Formatter().parse(pattern):
        text += literal
        if key is None:
            continue
        value, category = values[key]
        start = len(text)
        text += value
        if category:
            entities.append(dict(start=start, end=len(text), category=category))
    return text, entities


def build_cases(zip_path):
    with zipfile.ZipFile(zip_path) as archive:
        patients = {r['Id']: r for r in read_csv(archive, 'patients')}
        providers = {r['Id']: r for r in read_csv(archive, 'providers')}
        facilities = {r['Id']: r for r in read_csv(archive, 'organizations')}
        conditions, procedures = defaultdict(list), defaultdict(list)
        for row in read_csv(archive, 'conditions'):
            if row['DESCRIPTION'].endswith('(disorder)'):
                conditions[(row['PATIENT'], row['ENCOUNTER'])].append(row)
        for row in read_csv(archive, 'procedures'):
            if row['DESCRIPTION'].strip():
                procedures[(row['PATIENT'], row['ENCOUNTER'])].append(row)
        cases = defaultdict(list)
        for row in read_csv(archive, 'encounters'):
            pid, eid = row['PATIENT'], row['Id']
            pair = (pid, eid)
            if pid not in patients or pair not in conditions or pair not in procedures:
                continue
            if row['PROVIDER'] not in providers or row['ORGANIZATION'] not in facilities:
                continue
            if patients[pid]['BIRTHDATE'] > row['START'][:10]:
                continue
            cases[pid].append(dict(patient=patients[pid], encounter=row,
                                   conditions=conditions[pair], procedures=procedures[pair],
                                   provider=providers[row['PROVIDER']], facility=facilities[row['ORGANIZATION']]))
    return dict(cases)


def generate(source, output, seed=42, counts=(1000, 200, 200)):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use an empty output directory; existing datasets will not be overwritten.')
    rng = random.Random(seed)
    cases = build_cases(source)
    patients = sorted(cases)
    rng.shuffle(patients)
    if len(patients) < 15:
        raise ValueError('At least 15 eligible source patients are needed for patient-disjoint splits.')
    train_end = int(len(patients) * .72)
    val_end = train_end + (len(patients) - train_end) // 2
    groups = dict(zip(SPLITS, (patients[:train_end], patients[train_end:val_end], patients[val_end:])))
    output.mkdir(parents=True, exist_ok=True)
    summary = {}
    seen_dialogues, split_turn_texts = set(), {}
    all_ner, all_dialogues = {}, {}
    for split_index, (split, count) in enumerate(zip(SPLITS, counts)):
        members = groups[split]
        dialogues, ner, text_to_record = [], [], {}
        categories = Counter()
        for index in range(count):
            scenario = SCENARIOS[index % len(SCENARIOS)]
            attempts = 0
            while True:
                attempts += 1
                if attempts > 500:
                    raise ValueError('Unable to create enough distinct dialogues; add patterns/source patients.')
                pid = members[(index + attempts - 1) % len(members)]
                case = rng.choice(cases[pid])
                patient, encounter = case['patient'], case['encounter']
                condition = rng.choice(case['conditions'])
                procedure = rng.choice(case['procedures'])
                diagnosis = clean_term(condition['DESCRIPTION'])
                service = clean_term(procedure['DESCRIPTION'])
                if rng.random() < .5:
                    diagnosis = diagnosis.lower()
                if rng.random() < .5:
                    service = service.lower()
                name = ' '.join(clean_name(patient[k]) for k in ('FIRST', 'LAST'))
                symptom, negative = rng.sample(SYMPTOMS, 2)
                values = {
                    'name': (name, 'patient_name'), 'birth': (patient['BIRTHDATE'], 'birth_date'),
                    'sex': (rng.choice([patient['GENDER'], {'M': 'male', 'F': 'female'}[patient['GENDER']]]), 'sex'),
                    'address': (patient['ADDRESS'], 'patient_address'), 'city': (patient['CITY'], 'patient_city'),
                    'state': (patient['STATE'], 'patient_state'), 'zip': (patient['ZIP'], 'patient_zip'),
                    'date': (encounter['START'][:10], 'service_date'),
                    'diagnosis': (diagnosis, 'diagnosis'), 'procedure': (service, 'procedure'),
                    'facility': (case['facility']['NAME'], 'facility_name'),
                    'npi': (case['provider']['NPI'], 'rendering_npi'),
                    'symptom': (symptom, 'symptom'), 'negative': (negative, 'symptom'),
                }
                turns = []
                def add(topic, speaker, origin='synthea_derived'):
                    patterns = BANKS[topic][split_index]
                    pick = rng.randrange(len(patterns))
                    text, entities = render(patterns[pick], values)
                    turns.append(dict(speaker=speaker, text=text, entities=entities,
                                      template_id=f'{split}:{topic}:{pick}', fact_origin=origin))
                if scenario == 'visit':
                    add('name','patient'); add('date','doctor'); add('diagnosis','doctor'); add('procedure','doctor')
                elif scenario == 'demographics':
                    add('name','patient'); add('demographics','patient'); add('diagnosis','doctor'); add('symptom','patient','scripted_augmentation')
                elif scenario == 'address':
                    add('name','patient'); add('address','patient'); add('facility','doctor'); add('procedure','doctor')
                elif scenario == 'provider':
                    add('name','patient'); add('date','doctor'); add('npi','doctor'); add('facility','doctor')
                elif scenario == 'missing':
                    add('missing','patient','scripted_augmentation'); add('symptom','patient','scripted_augmentation'); add('diagnosis','doctor')
                elif scenario == 'no_entities':
                    prefixes = [
                        ('Could you explain how to find the {colour} {landmark} near the entrance?', 'Yes, please follow the signs beside that area.'),
                        ('Where should I wait after passing the {colour} {landmark}?', 'A staff member will show you where to sit.'),
                        ('Before we begin, is the area beside the {colour} {landmark} open?', 'The front desk can help with that question.'),
                    ]
                    colour = rng.choice(['blue','green','white','red','yellow','black','orange','purple','gray','brown'])
                    landmark = rng.choice(['door','bench','sign','desk','wall','window','gate','column','chair','cabinet','shelf','screen','planter','railing','notice board'])
                    a,b = prefixes[split_index]
                    turns = [dict(speaker='patient',text=a.format(colour=colour,landmark=landmark),entities=[],template_id=f'{split}:neutral:patient',fact_origin='scripted_augmentation'),
                             dict(speaker='doctor',text=b,entities=[],template_id=f'{split}:neutral:doctor',fact_origin='scripted_augmentation')]
                else:
                    add('name','patient')
                    if scenario in {'family','repeated_condition'}:
                        values['diagnosis'] = (rng.choice(FAMILY_CONDITIONS), 'diagnosis')
                    topic = {'negative_symptom':'negated','history':'historical','mixed_symptoms':'mixed','repeated_condition':'repeated'}.get(scenario, scenario)
                    add(topic, 'doctor' if scenario in {'uncertain','planned'} else 'patient', 'scripted_augmentation')
                    add('date','doctor')
                dialogue_text = '\n'.join(t['speaker'] + ': ' + t['text'] for t in turns)
                if dialogue_text not in seen_dialogues:
                    seen_dialogues.add(dialogue_text)
                    break
            dialogue_id = f'synthea_{split}_{index+1:04d}'
            for t in turns:
                # Remove duplicate utterances inside each split. Keep all full
                # dialogues and their source provenance in the companion file.
                if t['text'] not in text_to_record:
                    record_id = f'{dialogue_id}_t{turns.index(t)+1}'
                    record = dict(id=record_id, text=t['text'], entities=t['entities'])
                    text_to_record[t['text']] = record
                    ner.append(record)
                    categories.update(e['category'] for e in t['entities'])
                elif text_to_record[t['text']]['entities'] != t['entities']:
                    raise ValueError('Identical utterances have inconsistent labels.')
                t['ner_record_id'] = text_to_record[t['text']]['id']
            dialogues.append(dict(id=dialogue_id, patient_id=pid, encounter_id=encounter['Id'],
                                  scenario=scenario, turns=turns, source_condition_code=condition['CODE'],
                                  source_condition_system=condition['SYSTEM'],
                                  source_procedure_code=procedure['CODE'], source_procedure_system=procedure['SYSTEM']))
        for name, records in [('ner',ner),('conversations',dialogues)]:
            (output/f'{name}_{split}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records),encoding='utf-8')
        split_turn_texts[split] = set(text_to_record)
        all_ner[split], all_dialogues[split] = ner, dialogues
        summary[split] = dict(patients=len(members), dialogues=len(dialogues), annotated_utterances=len(ner),
                              entity_counts=dict(sorted(categories.items())),
                              scenarios=dict(Counter(d['scenario'] for d in dialogues)),
                              templates=len({t['template_id'] for d in dialogues for t in d['turns']}),
                              no_entity_utterances=sum(not r['entities'] for r in ner))
    for left_index,left in enumerate(SPLITS):
        for right in SPLITS[left_index+1:]:
            if split_turn_texts[left] & split_turn_texts[right]:
                raise ValueError('Utterance text leakage across splits.')
    for split in SPLITS:
        load_annotations(str(output/f'ner_{split}.jsonl'))
    train_labels = set(make_labels(all_ner['train']))
    for split in ('validation','test'):
        if not set(make_labels(all_ner[split])) <= train_labels:
            raise ValueError('An evaluation category is absent from training.')
    manifest = dict(generator_version=1, seed=seed, source_url=SOURCE_URL,
                    source_archive_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest(),
                    source_citation=SOURCE_DOI, eligible_source_patients=len(patients),
                    patient_splits=groups, splits=summary,
                    scope='Template-derived synthetic dialogue and NER spans; not original doctor-patient conversations.',
                    transformations=['Strip Synthea numeric name suffixes.', 'Strip SNOMED semantic-tag suffixes from displayed condition/procedure names.', 'Vary display casing and expand sex M/F to male/female in some examples.'],
                    safeguards=['Join conditions and procedures by both patient and encounter.', 'Use only disorder-tagged conditions as source diagnoses.', 'Keep source SNOMED codes as metadata, never as ICD/CPT labels.', 'Split patients and sentence patterns before generation.', 'Deduplicate utterances within each split.', 'Track scripted negation/family/uncertainty/history/planned/symptom situations separately from record-derived facts.'],
                    review_status='Automatically checked offsets/splits only. Human review remains required, especially for test dialogues.',
                    evaluation_limit='Held-out generated patterns measure synthetic generalization, not performance on real medical conversations.')
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (output/'review_sample.json').write_text(json.dumps({s:all_dialogues[s][:5] for s in SPLITS},ensure_ascii=False,indent=2)+'\n')
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True,help='Downloaded Synthea CSV sample ZIP')
    parser.add_argument('--output',default='data/synthea_ner')
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    result=generate(args.source,args.output,args.seed)
    print(json.dumps(result['splits'],indent=2))


if __name__=='__main__':
    main()
