Robust NER augmentation v2

This fictional development corpus supplements the original Synthea-derived
training set. It contains no recorded patient conversations and uses no hosted
inference API. The generator and complete annotation policy are in
scripts/build_robust_ner.py and manifest.json.

Training: 5,447 utterances, including 1,953 original training records.
Validation: 939 utterances, including 462 original validation records.
New synthetic test: 478 utterances, with no original test replay.
Authored challenge: 38 separately written cases in
  data/regressions/ner_challenge_v2.jsonl.

New supervision includes telephone/member-ID/currency hard negatives, complete
medical words, English/numeric dates, state names and abbreviations, street
addresses with apartment units, multiple people, corrections, and mixed
utterances up to 259 WordPiece tokens. Unsupported categories remain O.

The existing 13-label vocabulary is unchanged. All named-person candidates use
the legacy patient_name label; final patient/family/insured attribution is a
context/integration responsibility. Signatures and billing codes are not inferred.

Names and complete pattern versions are assigned to splits before generation.
Existing clinical terms can appear in multiple splits. Generated addresses are
fictional combinations and are not validated locations. High synthetic scores
must not be reported as real-world clinical accuracy.

Known user failure cases are regressions, not independent test evidence.
Do not change training or model selection based on the new test/challenge
results and continue calling those tests untouched.
