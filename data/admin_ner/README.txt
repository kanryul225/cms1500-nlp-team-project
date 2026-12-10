Admin-span NER development corpus

Synthetic BIO data for insurance, identifier, phone, referring-provider,
unable-to-work, hospitalization, and spoken billing-code spans. These
categories are O in the 13-label robust-v2 model. This is not clinical
ground truth and uses no hosted inference API.

Generate with:
  python -m scripts.build_admin_ner --output data/admin_ner

Train a second head without replacing models/bert-robust-v2:
  python -m scripts.train_ner --base-model models/bert-robust-v2 \
    --train data/admin_ner/ner_train.jsonl \
    --validation data/admin_ner/ner_validation.jsonl \
    --output models/bert-admin-ner --epochs 1 --max-length 128 --stride 32 \
    --batch-size 8 --expand-labels --freeze-layers 10
  python -m scripts.train_ner --materialize-head --output models/bert-admin-ner \
    --base-model models/bert-robust-v2

Set NLP_ADMIN_MODEL_PATH=models/bert-admin-ner to merge this head in
the pipeline. suggestions.py no longer re-extracts these spans; it keeps
Box 10, place of service, Self-copy, and catalog code lookup.
