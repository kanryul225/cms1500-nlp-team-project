"""Freeze a small authored challenge set separate from augmentation templates.

Fictional examples, not independently collected clinical data. Do not tune on
these results; known user regressions are evaluated separately.
"""
import hashlib
import json
from pathlib import Path
from scripts.build_synthea_ner import render


def main():
    cases=[
        ('Please put {name} on my patient record.',{'name':('Juliet Mercer','patient_name')}),
        ('The patient is {name}, not the subscriber on the insurance card.',{'name':("Nora O'Keefe",'patient_name')}),
        ('For this chart, my legal name reads {name}.',{'name':('Thomas Reed-Walsh','patient_name')}),
        ('My telephone can be reached at +1 (480) 555-0341.',{}),
        ('When you call, use 203.555.0179 rather than 203.555.0102.',{}),
        ('The subscriber identifier is BFX830012; renewal costs $72.50.',{}),
        ('Our policy expires on 2031-10-15. That is an insurance deadline.',{}),
        ('Invoice 57382 shows a balance of $608.25, payable in three installments.',{}),
        ('My PIN is 04217, and the invoice amount is $42.17.',{}),
        ('You have my birthday wrong; I was born {date}.',{'date':('July 9, 1983','birth_date')}),
        ('My date of birth is {date}; contact 480-555-0341 if needed.',{'date':('9 July 1983','birth_date')}),
        ('DOB {date}. I am {sex}.',{'date':('1983-07-09','birth_date'),'sex':('female','sex')}),
        ('The birth date should be {date}, and the insurance identifier is KLP-739105.',{'date':('07/09/1983','birth_date')}),
        ('I was born on {date}; the last digits of my telephone are 1983.',{'date':('July 9th, 1983','birth_date')}),
        ('My home address for this chart is {address}, {city}, {state} {zip}.',{'address':('73 Harbor Drive, Unit 6C','patient_address'),'city':('New Haven','patient_city'),'state':('CT','patient_state'),'zip':('06511','patient_zip')}),
        ('The address I provided is {address}, {city}, {state}, postal code {zip}.',{'address':('21 Linden Terrace','patient_address'),'city':('Tacoma','patient_city'),'state':('Washington','patient_state'),'zip':('98402','patient_zip')}),
        ('For the street enter {address}. The city is {city}, the state is {state}, and the ZIP is {zip}.',{'address':('7B Beacon Place','patient_address'),'city':('Brooklyn','patient_city'),'state':('New York','patient_state'),'zip':('11201','patient_zip')}),
        ('This encounter happened on {date}; I was born {birth}.',{'date':('October 3, 2026','service_date'),'birth':('February 12, 1974','birth_date')}),
        ('The appointment date for these services is {date}. It was not an insurance renewal.',{'date':('2026-10-03','service_date')}),
        ('I have {a}, but no {b} and no {c}.',{'a':('persistent cough','symptom'),'b':('fever','symptom'),'c':('nausea','symptom')}),
        ('There is {a} on my right side. My left side has no {b}.',{'a':('knee swelling','symptom'),'b':('pain','symptom')}),
        ('What bothers me most is {a}; the {b} has already stopped.',{'a':('shortness of breath','symptom'),'b':('dizziness','symptom')}),
        ('I underwent {procedure} when I was younger.',{'procedure':('appendectomy','procedure')}),
        ('No {procedure} has been done, but one might be arranged later.',{'procedure':('colonoscopy','procedure')}),
        ('We completed an {procedure}; an {other} is only being considered.',{'procedure':('ultrasound','procedure'),'other':('MRI','procedure')}),
        ('They treated the injury with {procedure}.',{'procedure':('arthroscopic meniscus repair','procedure')}),
        ('My father underwent {procedure}; I have not had that operation.',{'procedure':('splenectomy','procedure')}),
        ('The last confirmed diagnosis in my record is {diagnosis}.',{'diagnosis':('hypothyroidism','diagnosis')}),
        ('My mother has {a}; my father has {b}. Neither diagnosis has been confirmed for me.',{'a':('rheumatoid arthritis','diagnosis'),'b':('diabetes','diagnosis')}),
        ('The clinician is considering {diagnosis}, though it has not been established.',{'diagnosis':('pneumonia','diagnosis')}),
        ('My appointment was held at {facility}.',{'facility':("Saint Luke's Orthopedic Center",'facility_name')}),
        ('I attend {facility}, while my insurance carrier is Example Benefits.',{'facility':('Willow Creek Rheumatology','facility_name')}),
        ('This visit took place at {facility}; 206-555-0130 is their telephone.',{'facility':('Summit Family Clinic','facility_name')}),
        ('I work in radiology administration; this call is about insurance payments.',{}),
        ('No treatment was discussed. The care coordinator called about the outstanding $45 balance.',{}),
        ('For the rendering clinician, the recorded NPI is {npi}. The patient contact is 480-555-0341.',{'npi':('1234567890','rendering_npi')}),
        ('There is a billing code 99213 on the estimate, but no documented service is described here.',{}),
        ('My name is {name}. I was born {birth}. The contact is 203-555-0181. My address is {address}, {city}, {state} {zip}.',{'name':('Wendy Prescott','patient_name'),'birth':('September 2, 1971','birth_date'),'address':('91 Juniper Court, Apt 2A','patient_address'),'city':('Hartford','patient_city'),'state':('Connecticut','patient_state'),'zip':('06103','patient_zip')}),
    ]
    records=[]
    for i,(pattern,values) in enumerate(cases):
        text,entities=render(pattern,values)
        records.append({'id':f'challenge_v2_{i:03d}','text':text,'entities':entities})
    for split in ('train','validation'):
        texts={json.loads(line)['text'] for line in Path(f'data/robust_ner_v2/ner_{split}.jsonl').read_text().splitlines()}
        assert not texts&{r['text'] for r in records}
    output=Path('data/regressions/ner_challenge_v2.jsonl')
    if output.exists():raise ValueError('The challenge set is already frozen.')
    output.write_text(''.join(json.dumps(r)+'\n' for r in records))
    print({'records':len(records),'sha256':hashlib.sha256(output.read_bytes()).hexdigest()})

if __name__=='__main__':main()
