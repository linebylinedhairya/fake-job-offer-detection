from pathlib import Path

import joblib
import streamlit as st

from src.pipeline import clean_text
from src.warnings import find_language_rule_warnings, find_warning_rules


ARTIFACT = Path("artifacts/best_model.joblib")

st.set_page_config(
    page_title="OfferCheck | Job offer awareness",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .block-container {max-width: 1120px; padding-top: 2.2rem; padding-bottom: 4rem;}
    .hero {padding: 1.5rem 1.7rem; border-radius: 18px; border: 1px solid rgba(128,128,128,.25);
            background: linear-gradient(120deg, rgba(49,91,130,.18), rgba(30,120,100,.10)); margin-bottom: 1rem;}
    .eyebrow {font-size: .78rem; letter-spacing: .12em; text-transform: uppercase; opacity: .72; font-weight: 700;}
    .hero h1 {font-size: 2.35rem; margin: .25rem 0 .4rem;}
    .hero p {font-size: 1.03rem; max-width: 760px; margin-bottom: .3rem; opacity: .88;}
    .pill {display: inline-block; border-radius: 999px; border: 1px solid rgba(128,128,128,.35);
           padding: .25rem .65rem; font-size: .8rem; margin-top: .45rem;}
    div[data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.25); border-radius: 14px; padding: 1rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

model_ready = ARTIFACT.exists()
st.markdown(
    f"""<div class="hero"><div class="eyebrow">Student research prototype</div>
    <h1>🛡️ OfferCheck</h1>
    <p>Spot warning signs in a job posting and learn safer ways to verify an opportunity.</p>
    <span class="pill">{'English model ready' if model_ready else 'English model not installed'}</span>
    <span class="pill">Hindi &amp; Marathi checks are phrase rules only</span></div>""",
    unsafe_allow_html=True,
)
st.caption("A screening aid only. It cannot verify an employer or certify that an offer is safe.")

tab_check, tab_languages, tab_practice, tab_about = st.tabs(
    ["English check", "Hindi & Marathi", "Practice", "About"]
)

with tab_check:
    st.subheader("Check an English posting")
    st.write("Paste the job description text. The model score and phrase matches below are separate checks.")
    content = st.text_area(
        "Job posting",
        height=240,
        placeholder="Paste the job title, description, requirements, and application details…",
        help="Avoid including your own phone number, email, or other private information.",
        key="english",
        label_visibility="collapsed",
    )
    check = st.button("Check posting", type="primary", disabled=not model_ready, use_container_width=False)
    if not model_ready:
        st.info("The trained English model is not available in this deployment yet.")
    if check:
        cleaned = clean_text(content)
        if not cleaned:
            st.warning("Paste some job posting text first.")
        else:
            bundle = joblib.load(ARTIFACT)
            score = float(bundle["pipeline"].predict_proba([cleaned])[0, 1])
            threshold = float(bundle.get("threshold", .5))
            high_signal = score >= threshold
            st.divider()
            st.subheader("Screening result")
            left, right = st.columns([1, 2])
            with left:
                st.metric("Fake-class model score", f"{score:.0%}")
                st.caption(f"Decision cutoff: {threshold:.3f}")
            with right:
                if high_signal:
                    st.warning("The model found a higher fake-risk signal. Pause and verify the employer independently.")
                else:
                    st.info("The model found a lower fake-risk signal. This does not confirm that the offer is genuine.")
                st.progress(min(max(score, 0.0), 1.0))
            st.caption(f"Model: {bundle.get('model_name', 'trained classifier')}. The score is not a calibrated fraud probability or a safety guarantee.")

            st.markdown("#### Phrase-based warning indicators")
            hits = find_warning_rules(content)
            if hits:
                for hit in hits:
                    st.warning(f"**{hit['rule']}** · matched phrase: “{hit['evidence']}”")
            else:
                st.success("No configured warning phrase matched. The rules cover only a small set of patterns; no match does not mean safe.")
            st.caption("These transparent phrase matches are separate from the ML model and do not explain its score.")

with tab_languages:
    st.subheader("Hindi, Marathi & Hinglish phrase checks")
    st.warning("Rules only — this page has no multilingual ML model. It checks a small configured phrase list; no match does not mean safe.")
    lang = st.selectbox("Phrase set", ["Hindi / Hinglish", "Marathi / Hinglish"])
    multilingual_text = st.text_area("Message or posting", height=200, key="multi", placeholder="Paste a message to check configured phrases…")
    if st.button("Check phrases", key="check_phrases"):
        hits = find_language_rule_warnings(multilingual_text, lang)
        if hits:
            for hit in hits:
                st.warning(hit)
        else:
            st.info("No configured phrase matched. This is not a safety check or translation.")

with tab_practice:
    st.subheader("Practice spotting pressure tactics")
    st.info("SAFE SIMULATION · Fictional scenarios with fixed choices. Nothing is sent, and no personal details are requested.")
    scenario = st.selectbox("Fictional scenario", ["Work-from-home task offer", "Campus internship offer"])
    if scenario == "Work-from-home task offer":
        st.markdown("**[SIMULATION] Fictional recruiter:** “Earn ₹4,000 daily rating products. Pay a refundable ₹499 activation fee to start.”")
        choices = ["Pay the refundable fee", "Pause, verify independently, and do not pay to get work", "Send my bank OTP for verification"]
        safe_prefix = "Pause"
        response = "Good choice. Upfront fees and guaranteed easy income are warning signs. Find the company's official contact details independently and verify first."
    else:
        st.markdown("**[SIMULATION] Fictional campus recruiter:** “You are selected without an interview. Send a security deposit today to reserve your internship.”")
        choices = ["Pay to reserve the seat", "Verify with the institution using contact details you find independently", "Share my identity documents immediately"]
        safe_prefix = "Verify"
        response = "Good choice. Confirm the opportunity through independently sourced official contacts before paying or sharing documents."
    choice = st.radio("What would you do?", choices, key="practice_choice")
    if st.button("Review my choice", key="review_choice"):
        if choice.startswith(safe_prefix):
            st.success(response)
        else:
            st.warning("That choice carries risk. Do not send money, OTPs, or sensitive details under pressure; stop and verify independently.")

with tab_about:
    st.subheader("How to interpret this tool")
    st.markdown("""
    - **English model:** TF-IDF features with a scikit-learn classifier trained on EMSCAD.
    - **Separate warning rules:** visible phrase matches; they are not explanations of the model.
    - **Hindi / Marathi / Hinglish:** small phrase lists only, with no language understanding or ML prediction.
    - **Practice:** fixed fictional scam-awareness scenarios.
    """)
    st.markdown("#### Held-out EMSCAD evaluation")
    st.write("The validation-selected Logistic Regression with random oversampling achieved the following on one held-out test split:")
    m1, m2, m3 = st.columns(3)
    m1.metric("Fake-class precision", "85.6%")
    m2.metric("Fake-class recall", "83.6%")
    m3.metric("Fake-class F1", "84.6%")
    st.caption("3,495 test rows; 171 fake examples. Historical English EMSCAD data; this is not external or current scam validation.")
    st.markdown("#### Safer next steps")
    st.write("Verify the employer through contact information you find independently. Do not pay to obtain a job, share an OTP, or send sensitive documents under pressure. When uncertain, contact your institution or a trusted person.")
    st.caption("A lower score, absent warning phrase, or positive model result is never proof that an offer is genuine.")

