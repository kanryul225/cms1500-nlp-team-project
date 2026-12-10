"""Build source-tracked synthetic augmentation for the existing 13-label BERT.

Includes hard negatives, full-word medical spans, contact-number distractors,
and longer mixed-information utterances. Split-specific wording and identities
are fixed before generation. All medical facts are fictional, not real records.
"""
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

PATTERNS = {
 'negative': [
  ['My phone number is {phone}. My member ID is {member}. The estimated charge is {money}.', 'The insurer is {insurer}. Contact me at {phone}; policy {member}; estimate {money}.'],
  ['Call me at {phone}; my card identifier reads {member}, and the quoted amount is {money}.', 'Contact number: {phone}. Insurance company: {insurer}. Membership: {member}. Amount discussed: {money}.'],
  ['The telephone on file is {phone}. The insurance card shows {member}. The price quoted was {money}.', 'For contact use {phone}, for membership use {member}, and the estimated fee is {money}.'],
 ],
 'identity': [
  ['My name is {name}. I was born on {birth}, and I am {sex}. My phone number is {phone}.', 'Patient name: {name}. Date of birth: {birth}. Sex: {sex}. Telephone: {phone}.'],
  ['Please record {name} as my name, {birth} as my birthday, and {sex} for sex. Call {phone}.', 'I am {name}; my birth date is {birth}; my sex is {sex}. My contact number is {phone}.'],
  ['You can register me as {name}. My birthday falls on {birth}, and my sex is {sex}. Reach me on {phone}.', 'For identification, my full name is {name}, DOB {birth}, sex {sex}. Telephone number {phone}.'],
 ],
 'address': [
  ['My current mailing address is {address}, {city}, {state} {zip}. My phone is {phone}.', 'I live at {address} in {city}, {state} {zip}. My card number is {member}.'],
  ['Please mail my documents to {address}, in {city}, {state}, ZIP {zip}. Phone: {phone}.', 'The street is {address}; city {city}; state {state}; postal code {zip}. Card ID: {member}.'],
  ['For postal delivery use {address}, {city}, {state}, with ZIP code {zip}. My telephone is {phone}.', 'My residence is located at {address}, {city}, {state} {zip}; my membership ID is {member}.'],
 ],
 'people': [
  ['My name is {name}. My husband is {relative}. His birthday is {relative_birth}. I was born on {birth}.', 'I am {name}. My sister, {relative}, was born on {relative_birth}. My birth date is {birth}.'],
  ['The patient speaking is {name}, born {birth}. My spouse is {relative}, born {relative_birth}.', 'I use the name {name}. My mother is {relative}; her date of birth is {relative_birth}. Mine is {birth}.'],
  ['My own birthday is {birth} and my name is {name}. The other name, {relative}, belongs to my spouse, born {relative_birth}.', 'For me record {name}, birthday {birth}. My parent is {relative}; their birthday is {relative_birth}.'],
 ],
 'procedure': [
  ['I had an {procedure} in {year}. I have never had a {other_procedure}.', 'We performed {procedure} during the visit. The charge discussed was {money}.'],
  ['My surgical history includes {procedure} in {year}. No {other_procedure} was performed.', 'The completed intervention was {procedure}. My telephone is {phone}.'],
  ['Back in {year}, I underwent {procedure}; I have not undergone {other_procedure}.', 'The treatment delivered today was {procedure}, and the quoted fee was {money}.'],
 ],
 'facility': [
  ["My mother's clinic is {facility}. I do not receive care there. My insurer is {insurer}.", "Today's visit is at {facility}. I previously went to {old_facility}. The insurer is {insurer}."],
  ['The clinic where I receive care is {facility}. My insurance company is {insurer}.', 'My previous care was provided at {old_facility}. This appointment is at {facility}.'],
  ['For the service location, record {facility}. My card lists {insurer} as my insurance company.', 'My relative visits {old_facility}, while my own visit is at {facility}.'],
 ],
 'symptoms': [
  ['I have {symptom} and {other_symptom}. I do not have {negative_symptom}.', 'I have no {symptom}, {other_symptom}, or {negative_symptom}.'],
  ['My current complaints are {symptom} and {other_symptom}; I deny {negative_symptom}.', 'I have not experienced {symptom}, {other_symptom}, or {negative_symptom}.'],
  ['Please note {symptom} together with {other_symptom}. There has been no {negative_symptom}.', 'When asked about {symptom}, {other_symptom}, and {negative_symptom}, my answer is no.'],
 ],
 'dates': [
  ['My birth date is {birth}. The date of this visit is {service_date}. I paid {money}.', 'My birthday is {birth}; we received services on {service_date}. The contact number is {phone}.'],
  ['For my DOB use {birth}. For the encounter date use {service_date}. My card ID is {member}.', 'I was born on {birth}; this appointment took place on {service_date}. The estimated bill was {money}.'],
  ['The birth date on my record reads {birth}. Today\'s service date is {service_date}. Phone {phone}.', 'My birthday falls on {birth}. The visit being documented occurred on {service_date}, and the estimated price was {money}.'],
 ],
 'numbers': [
  ['My old member ID was {member}. That card is no longer valid. The new phone is {phone}.', 'My apartment number is {apartment}. My insurance number is {member}. The amount paid was {money}.'],
  ['The invalid insurance identifier is {member}; replace my telephone with {phone}.', 'The payment receipt shows {money}; the policy identifier is {member}; the apartment is {apartment}.'],
  ['Please disregard membership {member}. My correct contact number is {phone}.', 'Neither apartment {apartment}, payment {money}, nor member ID {member} is a postal code.'],
 ],
 'correction': [
  ['Someone wrote {wrong_birth} as my birthday. That is wrong. My correct birth date is {birth}.', 'My old address was {old_address}, {old_city}, {old_state} {old_zip}. I now live at {address}, {city}, {state} {zip}.'],
  ['The earlier birth date, {wrong_birth}, was a mistake; the corrected date of birth is {birth}.', 'Please replace {old_address}, {old_city}, {old_state} {old_zip} with my current address {address}, {city}, {state} {zip}.'],
  ['An intake error lists my birthday as {wrong_birth}. Please correct my birth date to {birth}.', 'My previous home was {old_address}, {old_city}, {old_state} {old_zip}; my new home is {address}, {city}, {state} {zip}.'],
 ],
 'clinical': [
  ['My mother has {diagnosis}. I do not have {diagnosis}. We may schedule {procedure} next week.', 'The doctor suspects {diagnosis}, but it has not been confirmed. I previously had {other_diagnosis}.'],
  ['My father was diagnosed with {diagnosis}; I have not been diagnosed with {diagnosis}. A future {procedure} is under consideration.', 'We cannot rule out {diagnosis}. My history includes {other_diagnosis}.'],
  ['The family member affected by {diagnosis} is my sister. I remain free of {diagnosis}. We have not yet performed {procedure}.', 'Further evaluation is needed to establish {diagnosis}; the earlier diagnosis was {other_diagnosis}.'],
 ],
 'provider': [
  ['The rendering provider NPI is {npi}. The clinic is {facility}. My telephone is {phone}.', 'The clinician performing this service has NPI {npi}; my insurance card is {member}.'],
  ['For the treating clinician use NPI {npi}. These services were at {facility}. Contact {phone}.', 'The service provider identifier reads NPI {npi}; the membership ID reads {member}.'],
  ['The NPI belonging to the rendering clinician is {npi}, at {facility}. My phone number is {phone}.', 'Please distinguish provider NPI {npi} from my card identifier {member}.'],
 ],
 'nonmedical': [
  ['I work in rheumatology, but I am only here to discuss insurance. The phone is {phone}.', 'Please call {phone} about my member ID {member}. No diagnosis was provided.'],
  ['Our office handles radiology scheduling. This message concerns membership {member}, not a procedure.', 'The care coordinator can be reached on {phone}. The quoted price is {money}.'],
  ['I am employed in a cardiology department. This is a message about payment {money}.', 'The clinic administrator called {phone} regarding insurance ID {member}.'],
 ],
}

NAMES = [(['Alina','Morgan','Elliot','Rosa','Nolan','Priya','Jonah','Claire'],['Hartwell','Navarro','Benson','Keller','Laurent','Singh','Ortega','Morrison']),
         (['Elena','Felix','Sonia','Adrian','Mina','Colin'],['Rowland','Delgado','Abbott','Huang','Farrell','Guzman']),
         (['Irene','Darius','Lucia','Malcolm','Tessa','Omar'],['Callahan','Vargas','Hollis','Patel','Whitaker','Fischer'])]
PROCEDURES = ['appendectomy','cholecystectomy','colonoscopy','arthroscopy','physical therapy','chest X-ray','right knee X-ray','MRI','left wrist surgery','electrocardiogram','blood test','ultrasound','knee replacement','biopsy','vaccination','cataract surgery']
DIAGNOSES = ['asthma','diabetes','rheumatoid arthritis','pneumonia','hypertension','bronchitis','meniscus tear','knee sprain','migraine','hypothyroidism','urinary tract infection']
SYMPTOMS = ['cough','sore throat','fever','chest pain','shortness of breath','right knee pain','left knee pain','nausea','dizziness','swelling','headache','chills','pain in my right knee','pain in the left ankle']


def generate(output, counts=(3600,480,480), seed=31415):
    output=Path(output)
    if output.exists() and any(output.iterdir()):raise ValueError('Choose an empty output directory.')
    output.mkdir(parents=True,exist_ok=True)
    summaries={};texts={};profiles={};template_ids={}
    state_pairs=list(STATES.items())
    families=list(PATTERNS)
    for split_index,(split,count) in enumerate(zip(('train','validation','test'),counts)):
        rng=random.Random(seed+split_index)
        first,last=NAMES[split_index]
        profiles[split]=[f'{a} {b}' for a in first for b in last]
        rows=[];used=set();categories=Counter();scenarios=Counter();provenance=[]
        def fact(value,category=None):return (str(value),category)
        def values(i):
            year=rng.randint(1955,2002)
            birth=date(year,rng.randint(1,12),rng.randint(1,28))
            formats=['%Y-%m-%d','%m/%d/%Y','%B %d, %Y','%b %d, %Y','%d %B %Y']
            birth_string=birth.strftime(rng.choice(formats)).replace(' 0',' ')
            state_name,state_code=rng.choice(state_pairs)
            old_state_name,old_state_code=rng.choice(state_pairs)
            base=split_index*10000+i+10
            phone=f'{rng.choice([212,315,415,585,617,718,805,919])}-555-{rng.randint(1000,9999)}'
            if i%2:phone=f'({phone[:3]}) {phone[4:]}'
            return {
                'name':fact(rng.choice(profiles[split]),'patient_name'),
                'relative':fact(rng.choice(profiles[split]),'patient_name'),
                'birth':fact(birth_string,'birth_date'),
                'relative_birth':fact(date(rng.randint(1940,1990),rng.randint(1,12),rng.randint(1,28)).strftime(rng.choice(formats)),'birth_date'),
                'wrong_birth':fact(date(year,2,10).strftime(rng.choice(formats)),'birth_date'),
                'sex':fact(rng.choice(['M','F','male','female']),'sex'),
                'address':fact(f'{base} {rng.choice(["Oak","Maple","Willow","Cedar","Pine","Spruce"])} {rng.choice(["Street","Lane","Road","Avenue"])}'+(f', Apt {rng.randint(1,9)}{rng.choice("ABCD")}' if i%3==0 else ''),'patient_address'),
                'old_address':fact(f'{base+1} Elm Road','patient_address'),
                'city':fact(rng.choice(['Boston','Rochester','Albany','New York','San Diego','Portland','Austin','Dayton','Saint Louis']),'patient_city'),
                'old_city':fact(rng.choice(['Cambridge','Sacramento','Buffalo','San Francisco']),'patient_city'),
                'state':fact(state_name.title() if i%2 else state_code,'patient_state'),
                'old_state':fact(old_state_name.title() if i%2 else old_state_code,'patient_state'),
                'zip':fact(f'{rng.randint(1000,99999):05d}','patient_zip'),
                'old_zip':fact(f'{rng.randint(1000,99999):05d}','patient_zip'),
                'phone':fact(phone), 'member':fact(f'{rng.choice(["EXC","MEM","GRP","HLP"])}-{base:06d}'),
                'money':fact(f'${rng.randint(20,1900)}.{rng.randint(0,99):02d}'),
                'apartment':fact(f'{rng.randint(1,9)}{rng.choice("ABCD")}'),
                'insurer':fact(rng.choice(['ExampleCare','Example Health','Sample Benefits','Demo Insurance'])),
                'procedure':fact(rng.choice(PROCEDURES),'procedure'), 'other_procedure':fact(rng.choice(PROCEDURES),'procedure'),
                'diagnosis':fact(rng.choice(DIAGNOSES),'diagnosis'), 'other_diagnosis':fact(rng.choice(DIAGNOSES),'diagnosis'),
                'symptom':fact(rng.choice(SYMPTOMS),'symptom'), 'other_symptom':fact(rng.choice(SYMPTOMS),'symptom'), 'negative_symptom':fact(rng.choice(SYMPTOMS),'symptom'),
                'facility':fact(rng.choice(['Meadow','Brookside','Cedar','Pine Grove','Westside','Harbor','North Valley'])+' '+rng.choice(['Rheumatology','Medical Center','Community Clinic','Hospital','Family Practice','Radiology']),'facility_name'),
                'old_facility':fact(rng.choice(['Eastside','Riverside','Lakeview','South Shore'])+' '+rng.choice(['Hospital','Clinic','Orthopedics']),'facility_name'),
                'year':fact(rng.randint(1990,2020)),
                'service_date':fact(date(rng.randint(2020,2026),rng.randint(1,12),rng.randint(1,28)).strftime(rng.choice(formats)),'service_date'),
                'npi':fact(str(1000000000+base),'rendering_npi'),
            }
        for i in range(count):
            family=families[i%len(families)]
            chosen=[family]
            if i%7==0:chosen+=rng.sample([f for f in families if f!=family],2)
            if i%19==0:chosen+=rng.sample(families,5)
            row_text='';entities=[];ids=[]
            v=values(i)
            for part in chosen:
                variants=PATTERNS[part][split_index]
                variant=rng.randrange(len(variants));pattern=variants[variant]
                text,spans=render(pattern,v)
                offset=len(row_text)
                row_text+=text
                entities.extend({**e,'start':e['start']+offset,'end':e['end']+offset} for e in spans)
                row_text+=' '
                ids.append(f'{split}:{part}:{variant}')
            row_text=row_text.rstrip()
            if row_text in used:continue
            used.add(row_text)
            row={'id':f'robust_{split}_{i:05d}','text':row_text,'entities':entities}
            rows.append(row);categories.update(e['category'] for e in entities);scenarios.update(chosen)
            provenance.append({'id':row['id'],'template_ids':ids,'origin':'scripted_synthetic'})
        # Rehearse the original train/validation only; the new held-out set
        # remains separate and the original frozen test is never trained on.
        replay=[]
        if split!='test':
            replay=load_annotations(f'data/synthea_ner/ner_{split}.jsonl')
        full=replay+rows
        path=output/f'ner_{split}.jsonl'
        path.write_text(''.join(json.dumps(r)+'\n' for r in full))
        (output/f'provenance_{split}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in provenance))
        validated=load_annotations(str(path))
        summaries[split]={'records':len(validated),'new_records':len(rows),'replay_records':len(replay),'new_category_mentions':dict(categories),'scenario_counts':dict(scenarios),'no_entity_new_records':sum(not r['entities'] for r in rows),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        texts[split]={r['text'] for r in full};template_ids[split]={x for r in provenance for x in r['template_ids']}
    for left,right in [('train','validation'),('train','test'),('validation','test')]:
        if texts[left]&texts[right]:raise ValueError('Text leakage between splits.')
        if set(profiles[left])&set(profiles[right]):raise ValueError('Identity leakage between splits.')
        if template_ids[left]&template_ids[right]:raise ValueError('Template leakage between splits.')
    manifest={'seed':seed,'splits':summaries,'identity_pools':profiles,'labels':make_labels(load_annotations(str(output/'ner_train.jsonl'))),
              'scope':'Synthetic development and stress-test corpus. Shared task terminology can overlap between splits; not a clinical generalization estimate.',
              'annotation_policy':['Exact complete spans including punctuation inside dates and full street plus apartment.', 'All named-person and DOB candidates use legacy patient_name/birth_date labels; final person role remains a B/integration responsibility.', 'Telephone, policy/member IDs, amounts, standalone historical years, insurers, department specialties, and generic care words are O unless inside another explicitly annotated entity.', 'Procedures include negated, planned, historical and performed mentions; A never assigns assertion or timing.', 'Geographic values are fictional combinations for extraction, not verified addresses.', 'Original train and validation are replayed only in matching partitions; neither old nor new test data is included in training.']}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(summaries,indent=2))
    return manifest

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',default='data/robust_ner_v2');a=p.parse_args();generate(a.output)
