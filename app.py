"""Local claim preparation workspace. Run: streamlit run app.py."""
import json
import html
import os
import re
from dataclasses import asdict

import streamlit as st

os.environ.setdefault('NLP_MODEL_PATH', 'models/bert-robust-v2')
os.environ.setdefault('NLP_ADMIN_MODEL_PATH', 'models/bert-admin-ner')
os.environ.setdefault('CLAIM_CONTEXT_BACKEND', 'distilbert')
os.environ.setdefault('CLAIM_CONTEXT_CHECKPOINT_DIR', 'checkpoints/context')

from claim_app.pdf_export import CHECKS, export_pdf, render_preview
from claim_app.pipeline import run_pipeline
from claim_app.editor import apply_edits, draft_issues, normalize_field
from claim_app.review import summarize_review
from claim_app.form_fields import FIELD_BY_KEY
from claim_app.suggestions import build_suggestions
from claim_app.demos import DEMOS
PATIENT_KEYS = {'patient_name', 'birth_date', 'sex', 'patient_address', 'patient_city',
                'patient_state', 'patient_zip', 'patient_phone'}
PATIENT_LABELS = {'patient_name': 'Full name', 'birth_date': 'Date of birth', 'sex': 'Sex',
                  'patient_address': 'Street address', 'patient_city': 'City',
                  'patient_state': 'State', 'patient_zip': 'ZIP code', 'patient_phone': 'Phone number'}

st.set_page_config(page_title='Create an insurance claim', layout='wide', initial_sidebar_state='collapsed')
st.markdown('''<style>
[data-testid="stAppViewContainer"] {background:#f5f7fb;}
[data-testid="stHeader"] {height:0; background:transparent;}
[data-testid="stToolbar"], [data-testid="stSidebarCollapsedControl"], [data-testid="InputInstructions"], #MainMenu {display:none;}
.block-container {max-width:1120px; padding:2rem 2rem 4rem;}
html, body, [data-testid="stApp"] {font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; color:#172838; font-size:18px;}
h1 {font-size:2.25rem!important; font-weight:650!important; line-height:1.25!important; letter-spacing:-.6px;}
h2 {font-size:1.7rem!important; font-weight:600!important; line-height:1.35!important;}
h3 {font-size:1.35rem!important; font-weight:600!important;}
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li {font-size:18px!important; line-height:1.65!important; color:#243849;}
[data-testid="stWidgetLabel"] {min-height:30px; align-items:center;}
[data-testid="stWidgetLabel"] p {font-size:18px!important; font-weight:600!important; margin:0!important;}
.stTextInput input, .stTextArea textarea, [data-baseweb="select"] {font-size:18px!important; line-height:1.6!important;}
.stTextArea textarea {padding:16px 18px;}
[data-baseweb="select"] > div {min-height:52px;}
[data-baseweb="textarea"], [data-baseweb="input"], [data-baseweb="select"] > div {border:1px solid #b2bec9!important; border-radius:6px!important; background:#fff!important;}
.stButton button, .stDownloadButton button {min-height:54px; border-radius:6px; padding:12px 22px; box-shadow:none!important;}
.stButton button p, .stDownloadButton button p {font-size:18px!important; font-weight:600!important; line-height:1.4!important;}
button:is([kind^="primary"], [data-testid^="stBaseButton-primary"]) {background:#245f89!important; border:1px solid #245f89!important; color:#fff!important;}
button:is([kind^="primary"], [data-testid^="stBaseButton-primary"]) [data-testid="stMarkdownContainer"] *,
[data-testid="stFormSubmitButton"] button [data-testid="stMarkdownContainer"] * {color:#fff!important;}
[data-testid="stFormSubmitButton"] button {min-height:56px; border-radius:9px; font-size:18px; font-weight:600;}
button:is([kind^="primary"], [data-testid^="stBaseButton-primary"]):hover:not(:disabled) {background:#194b70!important; border-color:#194b70!important;}
button:is([kind^="primary"], [data-testid^="stBaseButton-primary"]):focus-visible {outline:3px solid #8db9db!important; outline-offset:3px;}
button:is([kind^="primary"], [data-testid^="stBaseButton-primary"]):disabled {background:#e4ebf1!important; border-color:#c4d0dc!important; color:#516678!important;}
button:is([kind^="primary"], [data-testid^="stBaseButton-primary"]):disabled [data-testid="stMarkdownContainer"] * {color:#516678!important;}
[data-testid="stTabs"] [role="tablist"] {gap:1.75rem; border-bottom:1px solid #ccd5df; margin-bottom:1.5rem;}
[data-testid="stTabs"] [role="tab"] {min-height:58px; padding:12px 0;}
[data-testid="stTabs"] [role="tab"] p {font-size:19px!important; font-weight:600;}
[data-testid="stExpander"] {border-color:#ccd5df; border-radius:6px;}
[data-testid="stExpander"] summary p {font-size:18px!important; font-weight:600;}
[data-testid="stImage"] {border:1px solid #d5dde5; padding:8px; background:#f5f7fa;}
[data-testid="stAlert"] {border-radius:6px;}
[data-testid="stVerticalBlock"] {gap:1rem;}
.page-intro {display:flex; align-items:center; gap:26px; padding:32px; margin-bottom:30px; border:1px solid #d3e3f0; border-radius:20px; border-top:4px solid #3476a5; background:#edf4fb;}
.page-intro-icon {width:78px; height:88px; display:flex; align-items:center; justify-content:center; flex-shrink:0; border-radius:17px; background:#245f89; box-shadow:0 7px 16px #1e4e711a;}
.page-intro-icon svg {width:43px; height:49px;}
.page-intro h1 {margin:0 0 12px!important; padding:0!important; color:#16364e; font-size:36px!important; line-height:1.25!important;}
.page-intro p {font-size:19px!important; line-height:1.6!important; color:#3e586c!important; margin:0; max-width:710px;}
.blank-list-intro {font-size:18px; color:#40586b; margin-bottom:18px;}
div[class*="st-key-empty_section_"] {border:1px solid #dbe3eb; border-radius:13px; padding:18px; background:#fcfdff; margin-bottom:12px;}
.empty-section-heading {display:flex; align-items:flex-start; justify-content:space-between; gap:12px; margin-bottom:12px;}
.empty-section-title {font-size:21px; font-weight:650; line-height:1.35; color:#1c3549;}
.blank-count-badge {display:inline-flex; align-items:center; flex-shrink:0; padding:6px 10px; border-radius:8px; background:#fce9e6; color:#963b31; font-size:18px; font-weight:650; line-height:1.4;}
ul.blank-field-list {list-style:none; padding:0; margin:0;}
ul.blank-field-list li {font-size:18px!important; line-height:1.5!important; padding:9px 0 9px 18px; border-bottom:1px solid #e6ebf1; position:relative;}
ul.blank-field-list li:last-child {border-bottom:none;}
ul.blank-field-list li::before {content:""; width:7px; height:7px; border:1.5px solid #c4756c; border-radius:2px; position:absolute; left:0; top:19px;}
div[class*="st-key-empty_section_"] [data-testid="stExpander"] {border:0; border-radius:0; background:transparent;}
@media(max-width:600px) {.page-intro {padding:22px; gap:18px; align-items:flex-start; flex-direction:column;} .page-intro-icon {width:56px; height:60px; border-radius:12px;} .page-intro-icon svg {width:30px; height:35px;} .page-intro h1 {font-size:30px!important;} .page-intro p {font-size:18px!important;}}

[data-testid="stTextInputRootElement"], [data-testid="stTextAreaRootElement"], [data-testid="stSelectbox"] div:has(> input[role="combobox"]) {border:1px solid #aebdcb!important; border-radius:9px!important; background:#fbfcfe!important;}
/* The shell owns height; its input must fit inside it, including padding. */
[data-testid="stTextInputRootElement"],
[data-testid="stSelectbox"] div:has(> input[role="combobox"]) {box-sizing:border-box; height:56px; min-height:56px; padding:0; display:flex; align-items:center;}
[data-testid="stTextInputField"], [data-testid="stSelectbox"] input {box-sizing:border-box; height:100%; min-height:0; margin:0; padding:0 16px; font-size:18px!important; line-height:1.5!important; background:transparent!important;}
[data-testid="stSelectbox"] div:has(> input[role="combobox"]) > button {align-self:center; display:flex; align-items:center; justify-content:center; min-width:40px; height:40px; padding:0 10px;}
[data-testid="stTextInputRootElement"]:focus-within,
[data-testid="stSelectbox"] div:has(> input[role="combobox"]):focus-within {outline:3px solid #b3d3ea; outline-offset:2px;}
/* Read the live browser value so unsaved edits also remove the empty state. */
div[class*="st-key-claim_field_"]:has(input:placeholder-shown) [data-testid="stTextInputRootElement"],
div[class*="st-key-claim_field_"]:has(input:placeholder-shown) [data-testid="stSelectbox"] div:has(> input[role="combobox"]),
div[class*="st-key-claim_field_"]:has(input[value="Leave blank"]) [data-testid="stSelectbox"] div:has(> input[role="combobox"]) {border-color:#d16e66!important; background:#ffedeb!important;}
div[class*="st-key-claim_field_"]:has(input:placeholder-shown) [data-testid="stWidgetLabel"] p,
div[class*="st-key-claim_field_"]:has(input[value="Leave blank"]) [data-testid="stWidgetLabel"] p {color:#923d36!important;}
.st-key-paired_fields [data-testid="stWidgetLabel"] {min-height:60px;}
@media(max-width:640px) {.st-key-paired_fields [data-testid="stWidgetLabel"] {min-height:30px;}}
.st-key-section_navigation {padding:24px; border:1px solid #d7e1eb; border-radius:14px; background:#f3f7fb; margin-bottom:8px;}
.section-summary {display:flex; align-items:center; justify-content:space-between; gap:20px; margin-bottom:14px;}
.section-name {font-size:25px; font-weight:650; line-height:1.3; color:#1b354d;}
.section-count {display:inline-flex; align-items:baseline; gap:5px; padding:10px 16px; border-radius:12px; background:#204e72; color:#fff; white-space:nowrap;}
.section-count strong {font-size:34px; line-height:1; font-weight:700;}
.section-count .total {font-size:23px; color:#d4e4f1;}
.section-count .count-label {font-size:18px; margin-left:6px; color:#fff;}
.section-progress {height:9px; border-radius:8px; background:#dce6ef; overflow:hidden; margin-bottom:12px;}
.section-progress span {height:100%; display:block; background:#3476a5; border-radius:8px;}
.section-remaining {font-size:18px; color:#526779;}
.nav-count {display:flex; align-items:center; justify-content:center; gap:4px; min-height:54px; border-radius:9px; padding:8px 10px; font-size:22px; font-weight:650; background:#e5edf5; color:#234e70; white-space:nowrap;}
.nav-count.is-empty {background:#fcebe8; color:#a43e35;}
.nav-count.is-complete {background:#e2f2ec; color:#1e6a50;}
.st-key-section_picker [data-testid="stVerticalBlock"] {gap:10px;}
[data-testid="stPopoverBody"]:has(.st-key-section_picker) {width:min(640px, calc(100vw - 32px))!important; max-width:calc(100vw - 32px)!important; max-height:72vh; overflow-y:auto; padding:20px; border:1px solid #cad7e3; border-radius:14px; box-shadow:0 14px 40px #17344d20;}
[data-testid="stForm"] {border:1px solid #dce3eb; border-radius:14px; padding:26px;}
@media(max-width:600px) {.st-key-section_navigation {padding:16px;} .section-summary {align-items:flex-start; gap:12px;} .section-name {font-size:22px;} .section-count {padding:9px 12px;} .section-count strong {font-size:28px;} .section-count .count-label {display:none;} [data-testid="stForm"] {padding:16px;}}
@media(max-width:760px) {.block-container {padding:1.5rem 1rem 3rem;} h1 {font-size:1.9rem!important;} [data-testid="stTabs"] [role="tablist"] {gap:1.1rem; flex-wrap:wrap;}}

.st-key-transcript_panel {padding:28px; background:#fff; border:1px solid #dce4ee; border-radius:18px; box-shadow:0 6px 22px #1e3a5806; margin-bottom:12px;}
[data-testid="stTabs"] [role="tablist"] {gap:6px; padding:6px; border:1px solid #dfe6ee; background:#e9eff6; border-radius:13px;}
[data-testid="stTabs"] [role="tab"] {flex:1; justify-content:center; padding:12px 18px; border-radius:9px; border:0; transition:background .15s ease;}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {background:#fff; box-shadow:0 2px 7px #1d3c5510;}
[data-testid="stTabs"] [role="tab"] p {text-align:center;}
.st-key-section_navigation {background:#fff; border:1px solid #dce4ee; box-shadow:0 3px 12px #1e3a5805;}
[data-testid="stForm"] {background:#fff; box-shadow:0 4px 18px #1e3a5805;}
.st-key-section_picker div[class*="st-key-section_option_"] {padding:2px 8px; border-radius:9px; border:1px solid transparent; background:#fff;}
.st-key-section_picker div[class*="st-key-section_option_"]:hover {background:#f3f7fc;}
.st-key-section_picker div[class*="_active"] {background:#edf5fc!important; box-shadow:inset 3px 0 #3476a5;}
.st-key-section_picker [data-testid="stButton"] button {min-height:46px; justify-content:flex-start; text-align:left; padding:8px 10px!important; border:0!important; background:transparent!important;}
.st-key-section_picker [data-testid="stButton"] button p {text-align:left; font-weight:500!important; color:#203b52!important;}
.st-key-section_picker div[class*="_active"] [data-testid="stButton"] button p {font-weight:650!important; color:#1b5f8b!important;}
.st-key-section_picker .nav-count {min-height:36px; margin:4px 0; padding:5px 10px; border-radius:8px; font-size:18px; background:#e8eff7; color:#2b577b;}
.st-key-section_picker .nav-count.is-empty {background:#f0f3f7; color:#64758a;}
.st-key-section_picker .nav-count.is-complete {background:#e2f2e9; color:#236246;}
.st-key-section_picker [data-testid="stExpander"] {border:0; border-top:1px solid #e0e6ee; border-radius:0; background:#fff;}
.st-key-section_picker [data-testid="stVerticalBlock"] {gap:5px;}
[data-testid="stPopoverBody"]:has(.st-key-section_picker) {padding:20px 14px; border:1px solid #d8e2ed; box-shadow:0 16px 48px #16365224;}
@media(max-width:760px) {.st-key-transcript_panel {padding:18px;} [data-testid="stTabs"] [role="tab"] {padding:10px 7px;} [data-testid="stTabs"] [role="tab"] p {white-space:normal; font-size:18px!important;}}
div[class*="st-key-claim_field_"][class*="_has_suggestion"] [data-testid="stWidgetLabel"] p::after {
    content:""; display:inline-block; width:8px; height:8px; margin-left:8px; border-radius:50%;
    background:#d03b31; vertical-align:middle;
}
</style>''', unsafe_allow_html=True)


def load_sample():
    title = st.session_state.get('demo_choice')
    chosen = next((demo for demo in DEMOS if demo['title'] == title), None)
    if chosen is None:
        return
    st.session_state.conversation = chosen['text']
    st.session_state.pop('result', None)


@st.cache_data(max_entries=8, show_spinner=False)
def preview_image(pdf):
    return render_preview(pdf)


def section_for(item):
    if item.manual_only:
        return 'Signatures and consent'
    if item.key in PATIENT_KEYS:
        return 'Patient information'
    if item.section == 'Patient and insurance':
        return 'Insurance details'
    if item.section == 'Payer':
        return 'Insurance company'
    if item.section == 'Clinical and claim':
        return 'Visit information'
    if item.section == 'Billing and providers':
        if item.key.startswith('facility_'):
            return 'Where care was provided'
        if item.key.startswith('billing_provider_') or item.key == 'provider_npi':
            return 'Billing provider'
        return 'Charges and payment'
    return item.section


def choose_section(group):
    st.session_state.claim_section = group


def plain_reason(reason):
    """Translate diagnostic wording without changing or concealing the issue."""
    if 'source evidence' in reason.lower() or 'offset' in reason.lower():
        return 'This information could not be read reliably. Check the conversation before entering it.'
    if 'conflict' in reason.lower():
        return 'Different information was found for this item. Please confirm which is correct.'
    if 'ZIP' in reason:
        return 'This does not look like a complete ZIP code. Enter the correct five-digit ZIP or ZIP+4.'
    if 'Only affirmed' in reason or 'Planned or unresolved' in reason:
        return 'This information was not clearly confirmed in the conversation. Please check it before using it.'
    return reason


def readable_error(message):
    for key in sorted(FIELD_BY_KEY, key=len, reverse=True):
        label = PATIENT_LABELS.get(key, FIELD_BY_KEY[key].label)
        message = re.sub(r'\b' + re.escape(key) + r'\b', lambda match: label, message)
    return message


st.markdown('''<section class="page-intro" aria-labelledby="page-title">
<div class="page-intro-icon" aria-hidden="true"><svg viewBox="0 0 40 48" fill="none" xmlns="http://www.w3.org/2000/svg"><path d="M8 3h17l9 9v32H8V3Z" stroke="white" stroke-width="2.4" stroke-linejoin="round"/><path d="M25 3v10h9M14 20h14M14 26h10M14 34l4 4 9-10" stroke="white" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg></div>
<div><h1 id="page-title">Create an insurance claim</h1><p>Start with the doctor–patient conversation.<br>Review the filled form, add any missing details, and download your PDF.</p></div>
</section>''', unsafe_allow_html=True)
with st.container(key='transcript_panel'):
    st.subheader('Doctor–patient conversation')
    st.radio('Example conversations', [demo['title'] for demo in DEMOS], key='demo_choice',
             index=None, horizontal=True, on_change=load_sample,
             help='Choose an example to paste it into the conversation.')
    text = st.text_area('Conversation', key='conversation', height=320,
                        label_visibility='collapsed',
                        placeholder='Doctor: What brings you in today?\nPatient: My name is Alex Sample. I have had a cough for five days.\n\nPaste the rest of the conversation here.')
    # Keep the transcript visible and editable throughout the entire workflow.
    create = st.button('Fill in my form', type='primary', use_container_width=True)
    if create:
        if not text.strip():
            st.warning('Enter a conversation above, or choose an example.')
            st.stop()
        st.session_state.pop('result', None)
        try:
            with st.spinner('Reading the conversation and filling your form…'):
                result = run_pipeline(text)
        except (ValueError, NotImplementedError, OSError, ImportError, RuntimeError) as exc:
            st.error('The form could not be created. Your conversation is still here. Please try again.')
            with st.expander('See the error details'):
                st.write(str(exc))
        else:
            st.session_state.result = result
            st.session_state.input_snapshot = text
            st.session_state.generation = st.session_state.get('generation', 0) + 1
            st.session_state.rejected_suggestions = set()
            st.rerun()

result = st.session_state.get('result')
if result is None:
    st.stop()
if st.session_state.input_snapshot != text:
    st.warning('You changed the conversation. Select Fill in my form again to update the results.')
    st.stop()

missing = [f for f in result.fields if not f.value.strip()]
review_rows, review_counts = summarize_review(result, result.issues + draft_issues(result.fields))
pending_rows = [row for row in review_rows if row['Type'] != 'Excluded information']
st.divider()
st.subheader('Check your form')
st.write('Correct any details below. Leave information blank if it was not provided.')
if pending_rows:
    st.warning(f'{len(pending_rows)} items need checking. Open “Check these details” to see them.')
rejected_suggestions = st.session_state.get('rejected_suggestions', set())
suggestions, code_candidates = build_suggestions(result, rejected_suggestions)
result.codes = code_candidates
suggestion_keys = {s.field_key for s in suggestions}
if suggestions:
    st.markdown('''<style>
    [data-testid="stTabs"] [role="tablist"] [role="tab"]:nth-child(2)::after {
        content:""; width:8px; height:8px; border-radius:50%; background:#d03b31;
        margin-left:8px; box-shadow:0 0 0 3px #f8d0cc; flex-shrink:0;
    }
    </style>''', unsafe_allow_html=True)
form_tab, suggest_tab, review_tab, download_tab = st.tabs(['Edit your form', 'Suggested entries', 'Check these details', 'Preview and download'])

with form_tab:
    groups = list(dict.fromkeys(section_for(f) for f in result.fields))
    groups = ['Patient information'] + [g for g in groups if g != 'Patient information']
    section_counts = {
        group: (sum(bool(f.value.strip()) for f in result.fields if section_for(f) == group),
                sum(section_for(f) == group for f in result.fields))
        for group in groups
    }
    section = st.session_state.get('claim_section', 'Patient information')
    if section not in groups:
        section = 'Patient information'
    st.session_state.claim_section = section
    selected = [f for f in result.fields if section_for(f) == section]
    filled_count, total_count = section_counts[section]
    with st.container(key='section_navigation'):
        summary, change = st.columns([3, 1.2], vertical_alignment='center')
        with summary:
            st.markdown(f'''<div class="section-summary" data-section="{html.escape(section)}" data-filled="{filled_count}" data-total="{total_count}">
            <div class="section-name">{html.escape(section)}</div>
            <div class="section-count" role="status" aria-label="{filled_count} of {total_count} fields filled"><strong>{filled_count}</strong><span class="total">/ {total_count}</span><span class="count-label">filled</span></div></div>
            <div class="section-progress" aria-hidden="true"><span style="width:{100 * filled_count / total_count:.1f}%"></span></div>
            <div class="section-remaining">{total_count - filled_count} blank {'field' if total_count - filled_count == 1 else 'fields'}</div>''', unsafe_allow_html=True)
        with change:
            with st.popover('Change section', use_container_width=True):
                st.subheader('Choose a section')
                with st.container(key='section_picker'):
                    def section_option(group):
                        count, total = section_counts[group]
                        index = groups.index(group)
                        active = '_active' if group == section else ''
                        with st.container(key=f'section_option_{index}{active}'):
                            title_col, count_col = st.columns([3.5, 1], vertical_alignment='center')
                            title_col.button(group, key=f'claim_nav_{group}', on_click=choose_section, args=(group,), use_container_width=True)
                            state = 'is-empty' if count == 0 else ('is-complete' if count == total else '')
                            count_col.markdown(f'<div class="nav-count {state}" aria-label="{count} of {total} filled">{count} / {total}</div>', unsafe_allow_html=True)
                    for group in groups:
                        if not group.startswith('Service line '):
                            section_option(group)
                    with st.expander('Service lines', expanded=section.startswith('Service line ')):
                        for group in groups:
                            if group.startswith('Service line '):
                                section_option(group)
    st.write('Pink fields are blank, not necessarily required. Save changes to update the count.')
    with st.form(f'edit_{st.session_state.generation}_{st.session_state.get("edit_revision", 0)}_{section}'):
        values = {}

        def input_field(item):
            label = PATIENT_LABELS.get(item.key, item.label)
            if item.service_line:
                label = label.split(': ', 1)[-1]
            help_text = 'Check this value against the conversation.' if item.source_ids or item.status == 'review_required' else 'Enter this information if available, or leave it blank.'
            if item.manual_only:
                help_text = 'Enter only if you have the required permission.'
            marker = '_has_suggestion' if item.key in suggestion_keys else ''
            with st.container(key=f'claim_field_{item.key}{marker}'):
                if item.key in CHECKS:
                    options = [''] + list(dict.fromkeys(normalize_field(item.key, v) for v in CHECKS[item.key]))
                    if item.value and item.value not in options:
                        options.append(item.value)
                    display = lambda v: {'m': 'Male', 'f': 'Female', 'ssn': 'SSN', 'ein': 'EIN',
                                         'feca black lung': 'FECA / Black Lung', 'group health plan': 'Group health plan'}.get(v.casefold(), v) if v else 'Leave blank'
                    choice = st.selectbox(label, options, index=options.index(item.value) if item.value else None,
                                          format_func=display, placeholder='Choose an option', help=help_text)
                    values[item.key] = choice or ''
                else:
                    placeholder = 'For example, August 24, 1990' if 'birth_date' in item.key else 'Enter if available'
                    values[item.key] = st.text_input(label, value=item.value, help=help_text, placeholder=placeholder)

        if section == 'Patient information':
            by_key = {f.key: f for f in selected}
            input_field(by_key['patient_name'])
            for col, key in zip(st.columns(2), ['birth_date', 'sex']):
                with col:
                    input_field(by_key[key])
            input_field(by_key['patient_address'])
            for col, key in zip(st.columns([2, 1, 1.4]), ['patient_city', 'patient_state', 'patient_zip']):
                with col:
                    input_field(by_key[key])
            input_field(by_key['patient_phone'])
        else:
            # Start a fresh row for every pair: a wrapped label must not shift
            # every later control in just one column.
            with st.container(key='paired_fields'):
                for start in range(0, len(selected), 2):
                    for column, item in zip(st.columns(2), selected[start:start + 2]):
                        with column:
                            input_field(item)
        if st.form_submit_button('Save changes', type='primary', use_container_width=True):
            try:
                result.fields = apply_edits(result.fields, values)
            except ValueError as exc:
                st.error(f'Your changes were not saved. Please correct the following:\n{readable_error(str(exc))}')
            else:
                result.issues = [i for i in result.issues if i.target not in values]
                st.session_state.edit_revision = st.session_state.get('edit_revision', 0) + 1
                st.session_state.changes_saved = True
                st.rerun()
    if st.session_state.pop('changes_saved', False):
        st.success('Your changes have been saved.')
    with st.expander('See which fields are still blank'):
        st.markdown('<div class="blank-list-intro">Open a section to see what is missing. Only complete the fields that apply to this visit.</div>', unsafe_allow_html=True)
        incomplete_groups = [(group, [f for f in missing if section_for(f) == group]) for group in groups]
        incomplete_groups = [(group, items) for group, items in incomplete_groups if items]
        columns = st.columns(2)
        for index, (group, items) in enumerate(incomplete_groups):
            with columns[index % 2]:
                with st.container(key=f'empty_section_{index}'):
                    st.markdown(f'<div class="empty-section-heading"><span class="empty-section-title">{html.escape(group)}</span><span class="blank-count-badge">{len(items)} blank</span></div>', unsafe_allow_html=True)
                    with st.expander('View fields'):
                        rows = []
                        for item in items:
                            label = PATIENT_LABELS.get(item.key, item.label)
                            if ': ' in label:
                                label = label.split(': ', 1)[-1]
                            rows.append(f'<li data-field="{html.escape(item.key)}">{html.escape(label)}</li>')
                        st.markdown('<ul class="blank-field-list">' + ''.join(rows) + '</ul>', unsafe_allow_html=True)
        if not incomplete_groups:
            st.write('No blank fields remain.')

with suggest_tab:
    st.write('Nothing here is added automatically. Each idea comes from a simple rule, the conversation, '
             'or a small local code list. Add only the entries you have confirmed.')
    if not suggestions:
        st.write('No suggestions right now. Suggestions appear as the conversation and form provide more detail.')
    add_all = False
    if suggestions:
        add_all = st.button('Add all suggestions', type='primary', use_container_width=True,
                            key=f'sug_apply_all_{st.session_state.generation}')
    chosen_values = {}
    for index, suggestion in enumerate(suggestions):
        with st.container(border=True):
            item = FIELD_BY_KEY[suggestion.field_key]
            label = PATIENT_LABELS.get(suggestion.field_key, item.label)
            st.subheader(f'{label} (Box {item.box})')
            st.write(suggestion.reason)
            chosen = suggestion.value
            if len(suggestion.options) > 1:
                labels = dict(suggestion.options)
                chosen = st.selectbox('Choose the code to add', [value for value, _ in suggestion.options],
                                      format_func=lambda v, labels=labels: labels[v],
                                      key=f'sug_opt_{st.session_state.generation}_{suggestion.field_key}')
            elif len(suggestion.options) == 1:
                st.write(suggestion.options[0][1])
            else:
                st.write(f'Suggested entry: **{chosen}**')
            if suggestion.evidence:
                with st.expander('Read the original wording'):
                    st.write(suggestion.evidence)
            if suggestion.requires_pending:
                st.caption('Available after related suggestions are added, or with Add all suggestions.')
            chosen_values[suggestion.field_key] = chosen
            add_col, delete_col = st.columns(2)
            if add_col.button('Add to form', key=f'sug_apply_{st.session_state.generation}_{suggestion.field_key}',
                              use_container_width=True, disabled=suggestion.requires_pending):
                try:
                    result.fields = apply_edits(result.fields, {suggestion.field_key: chosen})
                except ValueError as exc:
                    st.error(readable_error(str(exc)))
                else:
                    result.issues = [i for i in result.issues if i.target != suggestion.field_key]
                    st.session_state.edit_revision = st.session_state.get('edit_revision', 0) + 1
                    st.rerun()
            if delete_col.button('Delete suggestion', key=f'sug_delete_{st.session_state.generation}_{suggestion.field_key}',
                                 use_container_width=True):
                st.session_state.rejected_suggestions = rejected_suggestions | {suggestion.field_key}
                st.rerun()
    if add_all and chosen_values:
        try:
            result.fields = apply_edits(result.fields, chosen_values)
        except ValueError as exc:
            st.error(readable_error(str(exc)))
        else:
            result.issues = [i for i in result.issues if i.target not in chosen_values]
            st.session_state.edit_revision = st.session_state.get('edit_revision', 0) + 1
            st.rerun()

with review_tab:
    if not pending_rows:
        st.write('No items were flagged. Please still check the form before using it.')
    for row in pending_rows:
        with st.container(border=True):
            label = {'Birth Date': 'Date of birth', 'Patient Zip': 'ZIP code', 'Diagnosis': 'Diagnosis', 'Procedure': 'Procedure or treatment'}.get(row['Item'], row['Item'])
            st.subheader(label)
            st.write(plain_reason(row['Reason']))
            if row['Values']:
                st.write('Information found: ' + row['Values'].replace(' | ', '; '))
            if row['Source']:
                with st.expander('Read the original wording'):
                    st.write(row['Source'])
    with st.expander('See details from the conversation'):
        if not result.findings:
            st.write('No details were identified. You can enter information directly in the form.')
        for finding in result.findings:
            with st.expander(f'{finding.category.replace("_", " ").title()}: {finding.value}'):
                status = {'affirmed': 'Reported', 'negated': 'Not present', 'uncertain': 'Not confirmed'}.get(finding.assertion, 'Needs checking')
                timing = {'current': 'Current', 'historical': 'Past', 'planned': 'Planned', 'unknown': 'Time not clear'}.get(finding.timing, 'Time not clear')
                subject = {'patient': 'Patient', 'family': 'Family member', 'unknown': 'Person not clear'}.get(finding.subject, (finding.subject or 'Person not clear').replace('_', ' ').capitalize())
                st.write(f'{status} · {timing} · {subject}')
                for source in finding.evidence:
                    st.write(source.quote)
    if review_counts['excluded_ids']:
        with st.expander('Why some details were left out'):
            st.write('Details about other people, previous addresses, and information requiring permission are kept out of automatic form filling. Check the original wording if something looks wrong.')
            for row in review_rows:
                if row['Type'] == 'Excluded information':
                    st.markdown(f'**{row["Item"]}**')
                    st.write(row['Values'])
                    if row['Source']:
                        st.write(row['Source'])

with download_tab:
    st.subheader('Your claim form')
    st.write('Save any edits first. This is a draft for review, not a submitted claim.')
    try:
        pdf = export_pdf(result.fields)
    except (ValueError, OSError) as exc:
        st.error('Some form entries need correcting before you can download the PDF.')
        st.write(readable_error(str(exc)))
    else:
        st.download_button('Download PDF', pdf, 'cms1500-claim-draft.pdf', 'application/pdf', type='primary', use_container_width=True)
        st.image(preview_image(pdf), use_container_width=True)
    with st.expander('More download options'):
        st.download_button('Download form data', json.dumps(asdict(result), indent=2), 'claim-draft.json', 'application/json')
