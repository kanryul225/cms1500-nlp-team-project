Local demo code catalogs for human-confirmed suggestions.

icd10cm_demo.csv  Small ICD-10-CM subset (diagnosis codes, Box 21). ICD-10-CM is
                  published by CDC/CMS and is in the public domain in the US.
hcpcs_demo.csv    Small HCPCS Level II subset (procedure/supply codes, Box 24D).
                  HCPCS Level II is published by CMS and is publicly available.

These are intentionally small demo subsets for the team project. They are not a
complete or current code set and must not be used for real claims. CPT codes
are deliberately absent: CPT is AMA-licensed content and is not shipped here,
so most professional procedures (for example office visits and X-rays) have no
local candidates.

Optional full ICD-10-CM catalog: download the "Code Descriptions in Tabular
Order" release from CMS (icd10cm_codes_<year>.txt, lines formatted as
"CODE    DESCRIPTION" with undotted codes) and save it in this directory as
icd10cm_codes.txt. claim_app/code_catalog.py prefers that file automatically
and inserts the decimal point after the third character.

All retrieval is local and lexical. Candidates are suggestions requiring human
confirmation; nothing is written to the form automatically.
