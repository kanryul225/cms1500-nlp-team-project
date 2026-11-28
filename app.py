"""Local web scaffold. Run: streamlit run app.py"""
import json
from dataclasses import asdict

import streamlit as st

from claim_app.demo import SAMPLE_TRANSCRIPT
from claim_app.pdf_export import PDF_EXPORT_READY, export_pdf
from claim_app.pipeline import run_pipeline

st.set_page_config(page_title="Conversation → Claim Draft", layout="wide")
st.title("Conversation → Claim Draft")
st.caption("NLP team project · Editor scaffold for the CMS-1500 field catalog")
st.info("This scaffold uses sample data. Model inference, the actual CMS-1500 preview, and PDF export are not implemented yet.")

mode_label = st.radio("Run mode", ["Sample demo", "Model (not implemented)"], horizontal=True)
text = st.text_area("Doctor–patient conversation", value=SAMPLE_TRANSCRIPT, height=220)
if st.button("Extract information and create draft", type="primary"):
    # Never keep an old result when a new run fails.
    st.session_state.pop("result", None)
    try:
        result = run_pipeline(text, mode="demo" if mode_label == "Sample demo" else "model")
    except (ValueError, NotImplementedError) as exc:
        st.error(str(exc))
    else:
        st.session_state.result = result
        st.session_state.input_snapshot = (text, mode_label)
        st.session_state.generation = st.session_state.get("generation", 0) + 1

result = st.session_state.get("result")
if result is not None:
    if st.session_state.input_snapshot != (text, mode_label):
        st.warning("The input or mode has changed. Run the pipeline again to update the results.")
    else:
        left, right = st.columns([1, 1])
        with left:
            st.subheader("Extracted information and source evidence")
            for finding in result.findings:
                with st.expander(f"{finding.category}: {finding.value}"):
                    st.json(asdict(finding))
            for issue in result.issues:
                st.warning(f"{issue.target}: {issue.message}")
        with right:
            st.subheader("Review and edit form values")
            st.caption("The catalog includes all numbered form areas except reserved boxes. Signature fields require a separate authorization process. The actual document layout is not implemented.")
            for item in result.fields:
                value = st.text_input(
                    f"Box {item.box} · {item.label}", value=item.value,
                    key=f"field_{st.session_state.generation}_{item.key}",
                )
                if value != item.value:
                    item.value = value
                    item.status = "user_entered" if value.strip() else "missing"
            missing = [f"{f.box}: {f.label}" for f in result.fields if not f.value.strip()]
            st.warning("Missing supported fields: " + ", ".join(missing)) if missing else st.success("All supported fields have values. This does not establish the validity of the complete claim.")
            st.caption("Extracted values are suggestions. Format and semantic validation of manually entered values are not implemented yet.")
            st.download_button("Download current results as JSON", json.dumps(asdict(result), ensure_ascii=False, indent=2), "claim-draft.json", "application/json")
            if PDF_EXPORT_READY:
                st.download_button("Download PDF", export_pdf(result.fields), "claim-draft.pdf", "application/pdf")
            else:
                st.button("Download PDF (not implemented)", disabled=True)
