from pathlib import Path
import joblib
import streamlit as st
from src.pipeline import clean_text
from src.warnings import find_warning_rules, find_language_rule_warnings

ARTIFACT = Path("artifacts/best_model.joblib")
st.set_page_config(page_title="OfferCheck | Fake Job Offer Awareness", page_icon="🛡️", layout="wide")
st.title("🛡️ OfferCheck")
st.caption("A student research prototype for job offer awareness. It cannot verify an employer or guarantee an offer is safe.")
tab_check, tab_languages, tab_practice, tab_about = st.tabs(["Check an offer", "Hindi & Marathi rules", "Safe practice simulation", "About & limitations"])

with tab_check:
    st.subheader("English ML prediction")
    if ARTIFACT.exists():
        bundle = joblib.load(ARTIFACT)
        content = st.text_area("Paste job posting text", height=220, key="english")
        if st.button("Analyze English posting", type="primary"):
            cleaned = clean_text(content)
            if not cleaned:
                st.warning("Enter some job posting text first.")
            else:
                probability = float(bundle["pipeline"].predict_proba([cleaned])[0, 1])
                threshold = float(bundle.get("threshold", .5))
                prediction = "Higher fake-risk signal" if probability >= threshold else "Lower fake-risk signal"
                st.metric("Model output", prediction)
                st.write(f"Fake-class score: **{probability:.1%}** · decision cutoff {threshold:.3f} · {bundle.get('model_name','model')}")
                st.caption("This is a model score, not a probability that the offer is actually fraudulent.")
                hits = find_warning_rules(content)
                st.markdown("**Rule-based warning indicators (separate from model):**")
                if hits:
                    for h in hits: st.write(f"- {h['rule']} — matched: “{h['evidence']}”")
                else: st.write("No configured warning phrases matched. That does not mean the offer is safe.")
    else:
        st.info("The English ML model is not trained yet. Add EMSCAD to data/raw and run `python -m src.train`.")
        st.text_area("Job posting text (training is required before an ML prediction is available)", height=180, disabled=True)
    st.caption("Rule hits are explainable phrase matches. They are not model explanations and do not confirm fraud.")

with tab_languages:
    st.subheader("Multilingual rules-only checks")
    st.warning("These phrase rules do not understand Hindi or Marathi and do not produce ML predictions. No match does not mean an offer is safe.")
    lang = st.selectbox("Choose rule set", ["Hindi / Hinglish", "Marathi / Hinglish"])
    content = st.text_area("Paste a message", height=200, key="multi")
    if st.button("Check configured phrases"):
        hits = find_language_rule_warnings(content, lang)
        if hits:
            for h in hits: st.write(f"⚠️ {h}")
        else: st.write("No configured phrase matched.")

with tab_practice:
    st.subheader("Safe scam-awareness simulation")
    st.info("Simulation only: fictional recruiter, fixed choices, no messaging, links, payment IDs, or personal data.")
    scenario = st.selectbox("Choose a fictional scenario", ["Work-from-home task offer", "Campus internship offer"])
    if scenario == "Work-from-home task offer":
        st.chat_message("assistant").write("[SIMULATION] Fictional recruiter: ‘Earn ₹4,000 daily by rating products. Pay a refundable ₹499 activation fee to start.’ What should you do?")
        choice = st.radio("Choose your response", ["Pay the refundable fee", "Pause, verify independently, and do not pay to get work", "Send my bank OTP so they can verify me"], key="sim1")
        if st.button("Review choice", key="review1"):
            if choice.startswith("Pause"):
                st.success("Good choice. Upfront fees and guaranteed easy income are warning signs. Verify the company through independently found official channels.")
            else: st.warning("Risky choice. Do not send money, OTPs, or sensitive details. Stop and verify independently.")
    else:
        st.chat_message("assistant").write("[SIMULATION] Fictional campus recruiter: ‘You are selected without an interview. Send a security deposit today to reserve your internship.’ What is the safest response?")
        choice = st.radio("Choose your response", ["Pay to reserve the seat", "Verify the internship with the institution using contact details you find independently", "Share my identity documents immediately"], key="sim2")
        if st.button("Review choice", key="review2"):
            if choice.startswith("Verify"):
                st.success("Good choice. Confirm the opportunity through independently sourced official contacts before sharing anything.")
            else: st.warning("Risky choice. Verify first; do not pay or share sensitive documents under pressure.")

with tab_about:
    st.subheader("How this prototype works")
    st.markdown("""- English: TF-IDF text features and a supervised scikit-learn classifier trained on EMSCAD.
- Hindi / Marathi / Hinglish: a small, explicit warning-phrase list only; no multilingual model.
- Warning indicators: transparent regular-expression checks, separate from the learned model.
- Practice: fixed, fictional safety-awareness scenarios.""")
    st.write("Dataset age, language coverage, label quality, and changing scam tactics limit reliability. Never rely on one score to accept an offer. Verify employer identity independently and never pay to obtain a job or share OTPs.")
