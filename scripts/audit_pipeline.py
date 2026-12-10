"""Run a reproducible regression set against actual saved A/B weights.

These hand-written cases are regression checks, not an independent accuracy
benchmark. Do not overwrite or relabel the frozen synthetic test evaluation.
"""
import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path


def cases():
    rows=[]
    for n, date in enumerate(['August 24, 1990','Aug. 24, 1990','24 August 1990','August 24th, 1990','1990-08-24','08/24/1990']):
        rows.append(dict(id=f'birthday_{n}',text=f'Patient: My birth date is {date}. I am male.',fields={'birth_date':'1990-08-24','sex':'M'}))
    for n, date in enumerate(['February 30, 1990','August 24','08/24/90','tomorrow']):
        rows.append(dict(id=f'invalid_birthday_{n}',text=f'Patient: My birth date is {date}.',fields={'birth_date':''}))
    rows.extend([
        dict(id='born',text='Patient: I was born on August 24, 1990.',fields={'birth_date':'1990-08-24'}),
        dict(id='dob_label',text='Patient: My DOB is August 24, 1990.',fields={'birth_date':'1990-08-24'}),
        dict(id='question',text='Doctor: Is your birth date August 24, 1990?',fields={'birth_date':''}),
        dict(id='family_birthday',text='Patient: My mother was born on August 24, 1990.',fields={'birth_date':''}),
        dict(id='birthday_conflict',text='Patient: My birth date is August 24, 1990. My birth date is August 25, 1990.',fields={'birth_date':''}),
        dict(id='ordinary_address',text='Patient: I live at 12 Oak Street in Boston, MA 02114.',fields={'patient_address':'12 Oak Street','patient_city':'Boston','patient_state':'MA','patient_zip':'02114'}),
        dict(id='labelled_address',text='Patient: For correspondence, use street 12 Oak Street, city Boston, state MA, postal code 02114.',fields={'patient_address':'12 Oak Street','patient_city':'Boston','patient_state':'MA','patient_zip':'02114'}),
        dict(id='full_state',text='Patient: My address is 12 Oak Street, Boston, Massachusetts 02114.',fields={'patient_state':'MA','patient_zip':'02114'}),
        dict(id='ordinary_name',text='Patient: My name is Alex Sample.',fields={'patient_name':'Alex Sample'}),
        dict(id='hyphen_name',text="Patient: My name is Anne-Marie O'Connor.",fields={'patient_name':"Anne-Marie O'Connor"}),
        dict(id='family_name',text='Patient: My mother is named Jane Sample.',fields={'patient_name':''}),
        dict(id='separate_negation',text='Patient: I have a cough, but I do not have a fever.',facts=[('symptom','cough','affirmed','patient'),('symptom','fever','negated','patient')]),
        dict(id='negated_list',text='Patient: I have no fever, cough or chest pain.',facts=[('symptom','fever','negated','patient'),('symptom','cough','negated','patient')]),
        dict(id='family_vs_patient',text='Patient: My mother has asthma. I do not have asthma.',facts=[('diagnosis','asthma','affirmed','family'),('diagnosis','asthma','negated','patient')]),
        dict(id='clinical_question',text='Doctor: Do you have a fever?',facts=[('symptom','fever','uncertain','patient')]),
        dict(id='uncertain_condition',text='Doctor: We cannot rule out pneumonia.',facts=[('diagnosis','pneumonia','uncertain','patient')]),
        dict(id='missing_insurance_codes',text='Patient: I have a cough.',fields={'insured_id':'','diagnosis_code':'','procedure_code':'','auto_accident':''}),
    ])
    rows.extend([
        dict(id='curly_negation',text="Patient: I don’t have a fever.",facts=[('symptom','fever','negated','patient')]),
        dict(id='planned_procedure',text='Doctor: We may perform a chest X-ray next week.',facts=[('procedure','chest X-ray','uncertain','patient','planned')]),
        dict(id='historical_asthma',text='Patient: I had asthma as a child.',facts=[('diagnosis','asthma','affirmed','patient','historical')]),
        dict(id='provider_question',text='Doctor: What is your name?',fields={'patient_name':''}),
        dict(id='future_birthday',text='Patient: My birth date is August 24, 2099.',fields={'birth_date':''}),
        dict(id='unlabelled_date',text='Patient: August 24, 1990.',fields={'birth_date':''}),
        dict(id='sex_female',text='Patient: My name is Sarah Sample. I am female.',fields={'sex':'F'}),
        dict(id='zip_leading_zero',text='Patient: My address is 12 Oak Street, Boston, MA 02114.',fields={'patient_zip':'02114'}),
        dict(id='name_no_signature',text='Patient: My name is Alex Sample.',fields={'patient_signature':'','insured_signature':'','provider_signature':''}),
    ])
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='output/audit/pipeline_regressions.json')
    args=parser.parse_args()
    os.environ.setdefault('NLP_MODEL_PATH','models/bert-synthea')
    os.environ['CLAIM_CONTEXT_BACKEND']='distilbert'
    from claim_app.pipeline import run_pipeline
    output=[]
    for case in cases():
        try:
            result=run_pipeline(case['text'])
            values={f.key:f.value for f in result.fields}
            facts={(f.category,f.value.casefold(),f.assertion,f.subject) for f in result.findings}
            timed_facts={(f.category,f.value.casefold(),f.assertion,f.subject,f.timing) for f in result.findings}
            failures=[f'{key}: expected {expected!r}; got {values.get(key)!r}' for key,expected in case.get('fields',{}).items() if values.get(key)!=expected]
            failures.extend(f'Missing context fact {expected!r}' for expected in case.get('facts',[]) if (expected[0],expected[1].casefold(),*expected[2:]) not in (timed_facts if len(expected)==5 else facts))
            row=dict(**case,passed=not failures,failures=failures,findings=[asdict(f) for f in result.findings],issues=[asdict(i) for i in result.issues])
        except Exception as exc:
            row=dict(**case,passed=False,failures=[f'{type(exc).__name__}: {exc}'])
        output.append(row)
        print(case['id'], 'PASS' if row['passed'] else 'FAIL', '; '.join(row['failures']),flush=True)
    report={'cases':len(output),'passed':sum(r['passed'] for r in output),'scope':'Hand-written learned-model regression checks, not an independent accuracy estimate.','results':output}
    path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2)+'\n')
    print(f"{report['passed']}/{report['cases']} cases passed")
    return 0 if report['passed']==report['cases'] else 1

if __name__=='__main__':raise SystemExit(main())
