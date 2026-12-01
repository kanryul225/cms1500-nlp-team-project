"""Context-classification examples for DistilBERT (Part B).

Training uses 200 handwritten mentions (160 development, 40 held-out).
Held-out quotes are paraphrases, not copies of training lines.
"""
from __future__ import annotations

from typing import TypedDict


class ContextExample(TypedDict):
    id: str
    split: str
    category: str
    value: str
    speaker: str
    quote: str
    turn: str
    assertion: str
    timing: str
    subject: str


def format_context_text(
    *,
    category: str,
    value: str,
    speaker: str,
    quote: str,
    turn: str,
) -> str:
    """Single sequence DistilBERT can classify, matching homework tokenization."""
    return (
        f"Category: {category}. Value: {value}. Speaker: {speaker}. "
        f"Quote: {quote} Turn: {turn}"
    )


def _ex(
    example_id: str,
    split: str,
    category: str,
    value: str,
    speaker: str,
    quote: str,
    assertion: str,
    timing: str,
    subject: str,
    turn: str | None = None,
) -> ContextExample:
    return {
        "id": example_id,
        "split": split,
        "category": category,
        "value": value,
        "speaker": speaker,
        "quote": quote,
        "turn": turn if turn is not None else quote,
        "assertion": assertion,
        "timing": timing,
        "subject": subject,
    }


# split, category, value, speaker, quote, assertion, timing, subject
_DEV: list[tuple[str, str, str, str, str, str, str, str]] = [
    ("dev", "patient_name", "Alex Example", "patient", "My name is Alex Example.", "affirmed", "current", "patient"),
    ("dev", "patient_name", "Priya Shah", "patient", "They call me Priya Shah.", "affirmed", "current", "patient"),
    ("dev", "patient_name", "Marcus Cole", "patient", "I go by Marcus Cole.", "affirmed", "current", "patient"),
    ("dev", "patient_name", "Elena Rossi", "patient", "My name is Elena Rossi.", "affirmed", "current", "patient"),
    ("dev", "birth_date", "1990-01-02", "patient", "My date of birth is January 2 1990.", "affirmed", "current", "patient"),
    ("dev", "birth_date", "1978-03-15", "patient", "I was born on March 15 1978.", "affirmed", "current", "patient"),
    ("dev", "birth_date", "1985-03-03", "patient", "DOB is March 3 1985.", "affirmed", "current", "patient"),
    ("dev", "sex", "female", "patient", "I am female.", "affirmed", "current", "patient"),
    ("dev", "sex", "male", "patient", "I am male.", "affirmed", "current", "patient"),
    ("dev", "sex", "female", "patient", "My sex is female.", "affirmed", "current", "patient"),
    ("dev", "service_date", "2024-03-01", "doctor", "The visit is March 1 2024.", "affirmed", "current", "patient"),
    ("dev", "service_date", "2023-06-12", "doctor", "Today's appointment is June 12 2023.", "affirmed", "current", "patient"),
    ("dev", "symptom", "cough", "patient", "I have had a cough for five days.", "affirmed", "current", "patient"),
    ("dev", "symptom", "sore throat", "patient", "I have a sore throat.", "affirmed", "current", "patient"),
    ("dev", "symptom", "chest pain", "patient", "I have chest pain.", "affirmed", "current", "patient"),
    ("dev", "symptom", "nausea", "patient", "I feel nauseated this morning.", "affirmed", "current", "patient"),
    ("dev", "symptom", "fatigue", "patient", "I have been exhausted all week.", "affirmed", "current", "patient"),
    ("dev", "symptom", "rash", "patient", "There is a rash on my arm.", "affirmed", "current", "patient"),
    ("dev", "symptom", "chills", "patient", "I woke up with chills.", "affirmed", "current", "patient"),
    ("dev", "symptom", "back pain", "patient", "My back has been aching today.", "affirmed", "current", "patient"),
    ("dev", "symptom", "runny nose", "patient", "I have a runny nose.", "affirmed", "current", "patient"),
    ("dev", "symptom", "headache", "patient", "I'm getting headaches this afternoon.", "affirmed", "current", "patient"),
    ("dev", "symptom", "fever", "patient", "I have had a fever since last night.", "affirmed", "current", "patient"),
    ("dev", "symptom", "shortness of breath", "patient", "I get short of breath when I walk.", "affirmed", "current", "patient"),
    ("dev", "symptom", "dizziness", "patient", "I feel dizzy when I stand up.", "affirmed", "current", "patient"),
    ("dev", "symptom", "vomiting", "patient", "I have been vomiting today.", "affirmed", "current", "patient"),
    ("dev", "symptom", "wheezing", "patient", "I have some wheezing.", "affirmed", "current", "patient"),
    ("dev", "symptom", "abdominal pain", "patient", "My stomach hurts.", "affirmed", "current", "patient"),
    ("dev", "symptom", "fever", "patient", "I do not have a fever.", "negated", "current", "patient"),
    ("dev", "symptom", "shortness of breath", "patient", "I deny shortness of breath.", "negated", "current", "patient"),
    ("dev", "symptom", "chest pain", "patient", "I deny chest pain.", "negated", "current", "patient"),
    ("dev", "symptom", "cough", "patient", "I don't have a cough.", "negated", "current", "patient"),
    ("dev", "symptom", "vomiting", "patient", "I have not had vomiting.", "negated", "current", "patient"),
    ("dev", "symptom", "night sweats", "patient", "No night sweats.", "negated", "current", "patient"),
    ("dev", "symptom", "headache", "patient", "I never get headaches.", "negated", "current", "patient"),
    ("dev", "symptom", "dizziness", "patient", "I am not dizzy.", "negated", "current", "patient"),
    ("dev", "symptom", "diarrhea", "patient", "I haven't had diarrhea.", "negated", "current", "patient"),
    ("dev", "symptom", "chills", "patient", "I deny chills.", "negated", "current", "patient"),
    ("dev", "symptom", "rash", "patient", "No rash.", "negated", "current", "patient"),
    ("dev", "symptom", "allergy", "patient", "I do not have any known drug allergies.", "negated", "current", "patient"),
    ("dev", "symptom", "fever", "patient", "No fever today.", "negated", "current", "patient"),
    ("dev", "symptom", "wheezing", "patient", "I am not wheezing.", "negated", "current", "patient"),
    ("dev", "symptom", "sore throat", "patient", "I don't have a sore throat.", "negated", "current", "patient"),
    ("dev", "symptom", "leg pain", "patient", "There is no leg pain.", "negated", "current", "patient"),
    ("dev", "symptom", "wheezing", "patient", "I might have some wheezing.", "uncertain", "current", "patient"),
    ("dev", "symptom", "fever", "patient", "I'm not sure if this is a fever.", "uncertain", "current", "patient"),
    ("dev", "symptom", "fatigue", "patient", "It could be just fatigue.", "uncertain", "current", "patient"),
    ("dev", "symptom", "sore throat", "patient", "Possibly a sore throat.", "uncertain", "current", "patient"),
    ("dev", "symptom", "chest pain", "patient", "This may be chest pain.", "uncertain", "current", "patient"),
    ("dev", "symptom", "dizziness", "patient", "I feel maybe a bit dizzy.", "uncertain", "current", "patient"),
    ("dev", "symptom", "headache", "patient", "I am unsure if I have a headache.", "uncertain", "current", "patient"),
    ("dev", "symptom", "nausea", "patient", "There is possible nausea.", "uncertain", "current", "patient"),
    ("dev", "symptom", "palpitations", "patient", "It appears I have palpitations.", "uncertain", "current", "patient"),
    ("dev", "symptom", "congestion", "patient", "It seems like congestion.", "uncertain", "current", "patient"),
    ("dev", "symptom", "migraine", "patient", "I used to have migraines.", "affirmed", "historical", "patient"),
    ("dev", "symptom", "ear pain", "patient", "As a child I had frequent ear pain.", "affirmed", "historical", "patient"),
    ("dev", "symptom", "back pain", "patient", "Years ago I had terrible back pain.", "affirmed", "historical", "patient"),
    ("dev", "symptom", "cough", "patient", "Last year I had a persistent cough.", "affirmed", "historical", "patient"),
    ("dev", "symptom", "night sweats", "patient", "I previously had night sweats.", "affirmed", "historical", "patient"),
    ("dev", "symptom", "rash", "patient", "I had a rash in the past.", "affirmed", "historical", "patient"),
    ("dev", "symptom", "seizure", "patient", "I had a seizure years ago.", "affirmed", "historical", "patient"),
    ("dev", "symptom", "joint pain", "patient", "Childhood joint pain resolved.", "affirmed", "historical", "patient"),
    ("dev", "symptom", "nausea", "patient", "My sister has nausea.", "affirmed", "current", "family"),
    ("dev", "symptom", "back pain", "patient", "My husband has back pain.", "affirmed", "current", "family"),
    ("dev", "symptom", "headache", "patient", "My mother gets headaches.", "affirmed", "current", "family"),
    ("dev", "symptom", "cough", "patient", "Dad has a chronic cough.", "affirmed", "current", "family"),
    ("dev", "symptom", "fever", "patient", "My son has a fever.", "affirmed", "current", "family"),
    ("dev", "symptom", "rash", "patient", "My daughter has a rash.", "affirmed", "current", "family"),
    ("dev", "symptom", "chest pain", "patient", "My wife has chest pain.", "affirmed", "current", "family"),
    ("dev", "symptom", "fatigue", "patient", "My brother has fatigue.", "affirmed", "current", "family"),
    ("dev", "symptom", "dizziness", "patient", "A coworker has dizziness.", "affirmed", "current", "other"),
    ("dev", "symptom", "rash", "patient", "My friend has a rash.", "affirmed", "current", "other"),
    ("dev", "symptom", "cough", "patient", "My roommate has a cough.", "affirmed", "current", "other"),
    ("dev", "symptom", "chest pain", "patient", "A neighbor mentioned chest pain.", "affirmed", "current", "other"),
    ("dev", "symptom", "headache", "patient", "A colleague has a headache.", "affirmed", "current", "other"),
    ("dev", "symptom", "fever", "patient", "My neighbor has a fever.", "affirmed", "current", "other"),
    ("dev", "diagnosis", "diabetes", "patient", "I have diabetes.", "affirmed", "current", "patient"),
    ("dev", "diagnosis", "asthma", "patient", "I have asthma.", "affirmed", "current", "patient"),
    ("dev", "diagnosis", "bronchitis", "doctor", "The diagnosis is bronchitis.", "affirmed", "current", "patient"),
    ("dev", "diagnosis", "hypertension", "patient", "I have hypertension.", "affirmed", "current", "patient"),
    ("dev", "diagnosis", "anemia", "doctor", "You have anemia.", "affirmed", "current", "patient"),
    ("dev", "diagnosis", "migraine", "patient", "I have migraine.", "affirmed", "current", "patient"),
    ("dev", "diagnosis", "eczema", "patient", "I have eczema.", "affirmed", "current", "patient"),
    ("dev", "diagnosis", "GERD", "patient", "I have GERD.", "affirmed", "current", "patient"),
    ("dev", "diagnosis", "arthritis", "patient", "I have arthritis.", "affirmed", "current", "patient"),
    ("dev", "diagnosis", "depression", "patient", "I have depression.", "affirmed", "current", "patient"),
    ("dev", "diagnosis", "diabetes", "patient", "I do not have diabetes.", "negated", "current", "patient"),
    ("dev", "diagnosis", "COVID-19", "patient", "I don't have COVID.", "negated", "current", "patient"),
    ("dev", "diagnosis", "pneumonia", "patient", "I do not have pneumonia.", "negated", "current", "patient"),
    ("dev", "diagnosis", "flu", "doctor", "This is not the flu.", "negated", "current", "patient"),
    ("dev", "diagnosis", "strep", "patient", "I do not have strep.", "negated", "current", "patient"),
    ("dev", "diagnosis", "asthma", "patient", "I don't have asthma.", "negated", "current", "patient"),
    ("dev", "diagnosis", "cancer", "patient", "I do not have cancer.", "negated", "current", "patient"),
    ("dev", "diagnosis", "hypertension", "patient", "I have never had hypertension.", "negated", "current", "patient"),
    ("dev", "diagnosis", "upper respiratory infection", "doctor", "I suspect an upper respiratory infection.", "uncertain", "current", "patient"),
    ("dev", "diagnosis", "pneumonia", "doctor", "This could be pneumonia.", "uncertain", "current", "patient"),
    ("dev", "diagnosis", "flu", "doctor", "Possible flu.", "uncertain", "current", "patient"),
    ("dev", "diagnosis", "strep", "doctor", "I am not sure if this is strep.", "uncertain", "current", "patient"),
    ("dev", "diagnosis", "COVID-19", "doctor", "We should rule out COVID-19.", "uncertain", "current", "patient"),
    ("dev", "diagnosis", "bronchitis", "doctor", "Likely bronchitis.", "uncertain", "current", "patient"),
    ("dev", "diagnosis", "appendicitis", "doctor", "I am not sure this is appendicitis.", "uncertain", "current", "patient"),
    ("dev", "diagnosis", "strep throat", "doctor", "We should rule out strep throat.", "uncertain", "current", "patient"),
    ("dev", "diagnosis", "migraine", "doctor", "This may be migraine.", "uncertain", "current", "patient"),
    ("dev", "diagnosis", "anemia", "doctor", "Possible anemia.", "uncertain", "current", "patient"),
    ("dev", "diagnosis", "gout", "doctor", "This might be gout.", "uncertain", "current", "patient"),
    ("dev", "diagnosis", "sinusitis", "doctor", "I suspect sinusitis.", "uncertain", "current", "patient"),
    ("dev", "diagnosis", "asthma", "patient", "I had asthma as a child.", "affirmed", "historical", "patient"),
    ("dev", "diagnosis", "hypertension", "patient", "History of hypertension.", "affirmed", "historical", "patient"),
    ("dev", "diagnosis", "eczema", "patient", "I had eczema as a child.", "affirmed", "historical", "patient"),
    ("dev", "diagnosis", "anemia", "patient", "I previously had anemia.", "affirmed", "historical", "patient"),
    ("dev", "diagnosis", "pneumonia", "patient", "I had pneumonia last year.", "affirmed", "historical", "patient"),
    ("dev", "diagnosis", "fracture", "patient", "I had a fracture years ago.", "affirmed", "historical", "patient"),
    ("dev", "diagnosis", "chickenpox", "patient", "I had chickenpox as a child.", "affirmed", "historical", "patient"),
    ("dev", "diagnosis", "diabetes", "patient", "My father has diabetes.", "affirmed", "current", "family"),
    ("dev", "diagnosis", "cancer", "patient", "My mother had cancer years ago.", "affirmed", "historical", "family"),
    ("dev", "diagnosis", "diabetes", "patient", "Family history of diabetes.", "affirmed", "historical", "family"),
    ("dev", "diagnosis", "dementia", "patient", "My grandmother has dementia.", "affirmed", "current", "family"),
    ("dev", "diagnosis", "heart disease", "patient", "My uncle had heart disease years ago.", "affirmed", "historical", "family"),
    ("dev", "diagnosis", "epilepsy", "patient", "My brother has epilepsy.", "affirmed", "current", "family"),
    ("dev", "diagnosis", "asthma", "patient", "My sister has asthma.", "affirmed", "current", "family"),
    ("dev", "diagnosis", "hypertension", "patient", "My mother has hypertension.", "affirmed", "current", "family"),
    ("dev", "diagnosis", "flu", "patient", "A friend was diagnosed with the flu.", "affirmed", "current", "other"),
    ("dev", "diagnosis", "COVID-19", "patient", "A coworker has COVID-19.", "affirmed", "current", "other"),
    ("dev", "diagnosis", "strep", "patient", "My neighbor has strep.", "affirmed", "current", "other"),
    ("dev", "procedure", "chest X-ray", "doctor", "We did a chest X-ray today.", "affirmed", "current", "patient"),
    ("dev", "procedure", "blood test", "doctor", "I had blood drawn this morning.", "affirmed", "current", "patient"),
    ("dev", "procedure", "EKG", "doctor", "We performed an EKG.", "affirmed", "current", "patient"),
    ("dev", "procedure", "stitches", "doctor", "We placed stitches.", "affirmed", "current", "patient"),
    ("dev", "procedure", "injection", "doctor", "I gave you an injection.", "affirmed", "current", "patient"),
    ("dev", "procedure", "ultrasound", "doctor", "We completed an ultrasound.", "affirmed", "current", "patient"),
    ("dev", "procedure", "nebulizer", "doctor", "You received a nebulizer treatment.", "affirmed", "current", "patient"),
    ("dev", "procedure", "vaccination", "doctor", "We administered the vaccine today.", "affirmed", "current", "patient"),
    ("dev", "procedure", "MRI", "doctor", "We did not do an MRI.", "negated", "current", "patient"),
    ("dev", "procedure", "colonoscopy", "doctor", "No colonoscopy was done today.", "negated", "current", "patient"),
    ("dev", "procedure", "surgery", "doctor", "We did not perform surgery.", "negated", "current", "patient"),
    ("dev", "procedure", "CT scan", "doctor", "A CT scan was not done.", "negated", "current", "patient"),
    ("dev", "procedure", "biopsy", "doctor", "We have not done a biopsy.", "negated", "current", "patient"),
    ("dev", "procedure", "intubation", "doctor", "The patient was not intubated.", "negated", "current", "patient"),
    ("dev", "procedure", "chest X-ray", "doctor", "We may do a chest X-ray next week.", "uncertain", "planned", "patient"),
    ("dev", "procedure", "colonoscopy", "doctor", "We will schedule a colonoscopy.", "affirmed", "planned", "patient"),
    ("dev", "procedure", "blood test", "doctor", "I am going to order a blood test tomorrow.", "affirmed", "planned", "patient"),
    ("dev", "procedure", "MRI", "doctor", "Plan for an MRI next month.", "affirmed", "planned", "patient"),
    ("dev", "procedure", "vaccine", "doctor", "You should get the vaccine next week.", "affirmed", "planned", "patient"),
    ("dev", "procedure", "X-ray", "doctor", "We may do an X-ray.", "uncertain", "planned", "patient"),
    ("dev", "procedure", "physical therapy", "doctor", "Plan for physical therapy next month.", "affirmed", "planned", "patient"),
    ("dev", "procedure", "EKG", "doctor", "We will schedule an EKG tomorrow.", "affirmed", "planned", "patient"),
    ("dev", "procedure", "surgery", "doctor", "We are planning surgery next week.", "affirmed", "planned", "patient"),
    ("dev", "procedure", "stress test", "doctor", "I am ordering a stress test.", "affirmed", "planned", "patient"),
    ("dev", "procedure", "surgery", "patient", "I previously had surgery.", "affirmed", "historical", "patient"),
    ("dev", "procedure", "tonsillectomy", "patient", "I previously had a tonsillectomy.", "affirmed", "historical", "patient"),
    ("dev", "procedure", "appendectomy", "patient", "I had my appendix out years ago.", "affirmed", "historical", "patient"),
    ("dev", "procedure", "ear tubes", "patient", "As a child I had tubes placed.", "affirmed", "historical", "patient"),
    ("dev", "procedure", "C-section", "patient", "I had a C-section last year.", "affirmed", "historical", "patient"),
    ("dev", "procedure", "knee replacement", "patient", "I had a knee replacement in the past.", "affirmed", "historical", "patient"),
    ("dev", "symptom", "fatigue", "unknown", "Fatigue is mentioned; the subject is unknown.", "affirmed", "unknown", "unknown"),
    ("dev", "diagnosis", "anemia", "unknown", "Someone mentioned anemia but it is unclear who.", "uncertain", "unknown", "unknown"),
    ("dev", "symptom", "seizure", "unknown", "A seizure was mentioned but it is unclear who.", "affirmed", "unknown", "unknown"),
    ("dev", "diagnosis", "fracture", "unknown", "Someone had a fracture in the past; subject unknown.", "affirmed", "historical", "unknown"),
    ("dev", "procedure", "scan", "unknown", "A scan was discussed; timing is unclear.", "affirmed", "unknown", "unknown"),
    ("dev", "symptom", "pain", "unknown", "Pain was noted without a clear subject.", "affirmed", "unknown", "unknown"),
]

_HELD: list[tuple[str, str, str, str, str, str, str, str]] = [
    ("heldout", "symptom", "fever", "patient", "I haven't had a fever at all.", "negated", "current", "patient"),
    ("heldout", "diagnosis", "diabetes", "patient", "Dad is the one with diabetes.", "affirmed", "current", "family"),
    ("heldout", "diagnosis", "diabetes", "patient", "I myself don't have diabetes.", "negated", "current", "patient"),
    ("heldout", "procedure", "chest X-ray", "doctor", "Maybe we'll get a chest film next week.", "uncertain", "planned", "patient"),
    ("heldout", "diagnosis", "pneumonia", "doctor", "This might be pneumonia.", "uncertain", "current", "patient"),
    ("heldout", "diagnosis", "asthma", "patient", "Asthma when I was little.", "affirmed", "historical", "patient"),
    ("heldout", "symptom", "cough", "patient", "I currently have a cough.", "affirmed", "current", "patient"),
    ("heldout", "symptom", "headache", "patient", "The person next door has a headache.", "affirmed", "current", "other"),
    ("heldout", "patient_name", "Nina Park", "patient", "She said her name is Nina Park.", "affirmed", "current", "patient"),
    ("heldout", "birth_date", "1988-04-21", "patient", "I was born April 21 1988.", "affirmed", "current", "patient"),
    ("heldout", "sex", "female", "patient", "I am a woman.", "affirmed", "current", "patient"),
    ("heldout", "service_date", "2024-08-08", "doctor", "We are here on August 8 2024.", "affirmed", "current", "patient"),
    ("heldout", "symptom", "sore throat", "patient", "My throat is sore right now.", "affirmed", "current", "patient"),
    ("heldout", "symptom", "chest pain", "patient", "Absolutely no chest pain.", "negated", "current", "patient"),
    ("heldout", "diagnosis", "flu", "doctor", "Could this be the flu?", "uncertain", "current", "patient"),
    ("heldout", "diagnosis", "hypertension", "patient", "I had high blood pressure in the past.", "affirmed", "historical", "patient"),
    ("heldout", "diagnosis", "dementia", "patient", "Grandma is living with dementia.", "affirmed", "current", "family"),
    ("heldout", "symptom", "cough", "patient", "A pal at work has a cough.", "affirmed", "current", "other"),
    ("heldout", "procedure", "EKG", "doctor", "We already finished the EKG.", "affirmed", "current", "patient"),
    ("heldout", "procedure", "MRI", "doctor", "No MRI today.", "negated", "current", "patient"),
    ("heldout", "procedure", "physical therapy", "doctor", "Going to book physical therapy for next month.", "affirmed", "planned", "patient"),
    ("heldout", "procedure", "tonsillectomy", "patient", "Tonsils came out when I was a kid.", "affirmed", "historical", "patient"),
    ("heldout", "symptom", "seizure", "unknown", "Not sure who had the seizure.", "uncertain", "unknown", "unknown"),
    ("heldout", "symptom", "fever", "patient", "My kid has a fever.", "affirmed", "current", "family"),
    ("heldout", "symptom", "nausea", "patient", "Denies any nausea.", "negated", "current", "patient"),
    ("heldout", "diagnosis", "gout", "doctor", "Suspect gout.", "uncertain", "current", "patient"),
    ("heldout", "diagnosis", "fracture", "patient", "I broke a bone years ago.", "affirmed", "historical", "patient"),
    ("heldout", "diagnosis", "strep", "patient", "Neighbor has strep throat.", "affirmed", "current", "other"),
    ("heldout", "procedure", "blood test", "doctor", "Will order labs tomorrow.", "affirmed", "planned", "patient"),
    ("heldout", "diagnosis", "cancer", "patient", "Never had cancer.", "negated", "current", "patient"),
    ("heldout", "diagnosis", "epilepsy", "patient", "Brother lives with epilepsy.", "affirmed", "current", "family"),
    ("heldout", "diagnosis", "anemia", "unknown", "Unclear who is anemic.", "uncertain", "unknown", "unknown"),
    ("heldout", "procedure", "colonoscopy", "doctor", "Plan is colonoscopy, not today.", "affirmed", "planned", "patient"),
    ("heldout", "symptom", "wheezing", "patient", "I used to wheeze as a child.", "affirmed", "historical", "patient"),
    ("heldout", "symptom", "nausea", "patient", "Roommate is nauseated.", "affirmed", "current", "other"),
    ("heldout", "diagnosis", "flu", "doctor", "We ruled out the flu.", "negated", "current", "patient"),
    ("heldout", "diagnosis", "sinusitis", "doctor", "Possible sinus infection.", "uncertain", "current", "patient"),
    ("heldout", "service_date", "2025-09-14", "doctor", "Appointment date is 09/14/2025.", "affirmed", "current", "patient"),
    ("heldout", "symptom", "wheezing", "patient", "I do not wheeze currently.", "negated", "current", "patient"),
    ("heldout", "diagnosis", "COVID-19", "patient", "A friend came down with COVID.", "affirmed", "current", "other"),
]


def handwritten_context_examples() -> list[ContextExample]:
    rows: list[ContextExample] = []
    for i, row in enumerate(_DEV, start=1):
        split, category, value, speaker, quote, assertion, timing, subject = row
        rows.append(_ex(f"d{i}", split, category, value, speaker, quote, assertion, timing, subject))
    for i, row in enumerate(_HELD, start=1):
        split, category, value, speaker, quote, assertion, timing, subject = row
        rows.append(_ex(f"h{i}", split, category, value, speaker, quote, assertion, timing, subject))
    return rows


def context_examples() -> list[ContextExample]:
    """Handwritten mentions used for DistilBERT training and NLP evaluation."""
    return handwritten_context_examples()


def examples_for_split(split: str) -> list[ContextExample]:
    return [ex for ex in context_examples() if ex["split"] == split]
