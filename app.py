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


@st.cache_resource(show_spinner=False)
def load_model(path: str, modified: float):
    return joblib.load(path)


theme = st.radio("Appearance", ["Dark", "Light"], horizontal=True, index=0, key="appearance")
dark = theme == "Dark"
if dark:
    bg, panel, panel2, fg, muted, line = "#100B17", "#191121", "#24192F", "#F6F0FB", "#B9ADC8", "#493752"
    accent, warm, accent2 = "#C7A8FF", "#F0A8D8", "#8060C7"
else:
    bg, panel, panel2, fg, muted, line = "#F3EFF8", "#FCFAFF", "#ECE5F4", "#271D30", "#72677D", "#D9CDE4"
    accent, warm, accent2 = "#7040B7", "#B45D9F", "#A58AD1"

st.markdown(
    f"""
    <style>
    :root {{ color-scheme: {'dark' if dark else 'light'}; --primary-color:{accent}; --st-color-primary:{accent}; }}
    [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{background:{bg}; color:{fg};}}
    [data-testid="stAppViewContainer"] {{background:{bg};}}
    [data-testid="stHeader"] {{background:transparent;}}
    .block-container {{max-width:1120px; padding-top:1rem; padding-bottom:4rem;}}
    .hero {{position:relative; display:flex; align-items:stretch; gap:2rem; overflow:hidden;
       border:1px solid {line}; border-top:5px solid {accent}; border-radius:3px;
       padding:1.65rem 1.8rem; margin:.35rem 0 1rem;
       background:linear-gradient(145deg, {panel} 0%, {panel2} 100%); box-shadow:7px 7px 0 {panel2}, 12px 12px 0 color-mix(in srgb, {accent2} 14%, {bg});}}
    .hero:before {{content:""; position:absolute; pointer-events:none; inset:8px; border:1px solid color-mix(in srgb, {accent} 25%, transparent);}}
    .hero-copy {{flex:1; min-width:0;}}
    .hero-mark {{width:180px; min-width:150px; border-left:1px solid {line}; padding:1rem 0 1rem 1.4rem;
       display:flex; flex-direction:column; justify-content:center; color:{muted}; font: .74rem 'Courier New', monospace; letter-spacing:.08em;}}
    .hero-mark strong {{font: 2.8rem Georgia,serif; letter-spacing:-.07em; color:{accent}; display:block; margin-bottom:.35rem;}}
    .cube-wrap {{position:relative; width:106px; height:88px; margin:0 auto .4rem; perspective:620px;}}
    .cube {{position:absolute; width:50px; height:50px; top:17px; left:28px; transform-style:preserve-3d;
       transform:rotateX(-25deg) rotateY(35deg); animation:cubeTurn 22s linear infinite;}}
    .cube-face {{position:absolute; width:50px; height:50px; border:1px solid {accent};
       background:color-mix(in srgb, {accent} 18%, {panel}); box-shadow:inset 0 0 18px color-mix(in srgb, {accent2} 30%, transparent);}}
    .cube-front {{transform:translateZ(25px);}}
    .cube-back {{transform:rotateY(180deg) translateZ(25px);}}
    .cube-right {{transform:rotateY(90deg) translateZ(25px); background:color-mix(in srgb, {accent2} 25%, {panel});}}
    .cube-left {{transform:rotateY(-90deg) translateZ(25px);}}
    .cube-top {{transform:rotateX(90deg) translateZ(25px); background:color-mix(in srgb, {warm} 24%, {panel});}}
    .cube-bottom {{transform:rotateX(-90deg) translateZ(25px);}}
    .cube-orbit {{position:absolute; inset:8px 5px; border:1px solid color-mix(in srgb, {accent2} 55%, transparent);
       border-radius:50%; transform:rotate(-25deg) rotateX(62deg);}}
    @keyframes cubeTurn {{from {{transform:rotateX(-25deg) rotateY(0deg);}} to {{transform:rotateX(-25deg) rotateY(360deg);}}}}
    .eyebrow {{font: .72rem 'Courier New',monospace; letter-spacing:.16em; text-transform:uppercase; color:{warm}; font-weight:700;}}
    .hero h1 {{font: 3rem Georgia,serif; letter-spacing:-.06em; margin:.35rem 0 .25rem; color:{fg};}}
    .wordmark-slash {{color:{warm}; font-weight:400; padding:0 .08em;}}
    .hero p {{font-size:1rem; color:{muted}; max-width:650px; margin:0;}}
    .badge {{display:inline-flex; align-items:center; border:1px solid {line}; padding:.34rem .55rem;
       color:{muted}; font: .73rem 'Courier New',monospace; margin:.9rem .35rem 0 0; background:{panel2};}}
    .surface {{border:1px solid {line}; border-left:3px solid {warm}; border-radius:3px; background:linear-gradient(145deg, {panel}, {panel2}); padding:1rem 1.15rem; box-shadow:3px 3px 0 color-mix(in srgb, {accent2} 14%, {bg});}}
    .info-card {{height:100%; border:1px solid {line}; border-top:2px solid {accent}; border-radius:3px; background:linear-gradient(145deg, {panel}, {panel2}); padding:1rem 1.05rem; box-shadow:3px 3px 0 color-mix(in srgb, {accent2} 14%, {bg});}}
    .info-card h4 {{margin:.1rem 0 .35rem; font-size:1rem; color:{fg};}}
    .info-card p {{font-size:.9rem; color:{muted}; margin:0;}}
    .micro {{font-size:.78rem; color:{muted};}}
    [data-testid="stMetric"] {{border:1px solid {line}; border-left:3px solid {accent}; background:{panel}; border-radius:3px; padding:1rem 1.1rem;}}
    [data-testid="stMetricLabel"] {{color:{muted};}}
    div[data-testid="stProgress"] > div > div {{background:{accent};}}
    .score-track {{height:10px; border-radius:99px; background:{panel2}; border:1px solid {line}; overflow:hidden; margin:.5rem 0 .8rem;}}
    .score-fill {{height:100%; border-radius:99px; transition:width .25s ease;}}
    [data-testid="stAppViewContainer"], [data-testid="stMarkdownContainer"],
    [data-testid="stWidgetLabel"], [data-testid="stRadio"] label,
    [data-testid="stRadio"] p, [data-testid="stTabs"] button,
    [data-testid="stSelectbox"] label {{color:{fg} !important;}}
    div[data-testid="stTabs"] button {{font-weight:600; font-family:'Courier New',monospace; font-size:.82rem;}}
    div[data-testid="stTabs"] [aria-selected="true"] {{color:{accent} !important;}}
    div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{background-color:{accent} !important;}}
    div[data-testid="stRadio"] input[type="radio"] {{accent-color:{accent} !important;}}
    textarea, input:not([type="radio"]), [data-baseweb="select"] > div {{
       background:{panel} !important; color:{fg} !important; border-color:{line} !important; border-radius:3px !important;}}
    textarea::placeholder, input::placeholder {{color:{muted} !important; opacity:.85;}}
    @media (prefers-reduced-motion: reduce) {{.cube {{animation:none;}}}}
    @media (max-width:680px) {{.hero {{gap:.8rem; padding:1.2rem;}} .hero-mark {{min-width:80px; width:80px; padding-left:.7rem;}} .hero-mark strong {{font-size:2rem;}} .hero h1 {{font-size:2.3rem;}} .cube-wrap {{transform:scale(.78); transform-origin:center; margin-bottom:-.4rem;}}}}
    </style>
    """,
    unsafe_allow_html=True,
)

model_ready = ARTIFACT.exists()
st.markdown(
    f"""<div class="hero"><div class="hero-copy"><div class="eyebrow">Employment safety &nbsp; / &nbsp; field guide 001</div>
    <h1>Offer<span class="wordmark-slash">/</span>Check</h1>
    <p>Read the signals. Check the source. Make your own call.</p>
    <span class="badge">{'●  MODEL ON · ENGLISH' if model_ready else '○  MODEL UNAVAILABLE'}</span>
    <span class="badge">⌘  HI / MR · PHRASE RULES</span></div>
    <div class="hero-mark"><div class="cube-wrap" aria-hidden="true"><div class="cube-orbit"></div><div class="cube">
    <i class="cube-face cube-front"></i><i class="cube-face cube-back"></i><i class="cube-face cube-right"></i>
    <i class="cube-face cube-left"></i><i class="cube-face cube-top"></i><i class="cube-face cube-bottom"></i>
    </div></div><strong>01</strong>JOB OFFER<br>FIELD NOTES</div></div>""",
    unsafe_allow_html=True,
)
st.caption("An extra pair of eyes on the wording. It cannot verify an employer or certify an offer as genuine.")

tab_check, tab_languages, tab_guide, tab_practice, tab_about = st.tabs(
    ["⌕  Check offer", "文  Language rules", "✦  Safety guide", "◉  Practice", "ⓘ  About"]
)

with tab_check:
    st.subheader("Review a job posting")
    st.write("Paste the job description. We show the learned model signal separately from the phrase checks.")
    content = st.text_area(
        "Job posting",
        height=225,
        placeholder="Paste the job title, description, requirements, and application details…",
        help="Avoid pasting your own phone number, email, address, or other private information.",
        key="english",
        label_visibility="collapsed",
    )
    check = st.button("✦  Analyze posting", type="primary", disabled=not model_ready)
    if not model_ready:
        st.info("The trained model is not available in this deployment yet.")
    if check:
        cleaned = clean_text(content)
        if not cleaned:
            st.warning("Paste some job posting text first.")
        else:
            bundle = load_model(str(ARTIFACT), ARTIFACT.stat().st_mtime)
            score = float(bundle["pipeline"].predict_proba([cleaned])[0, 1])
            threshold = float(bundle.get("threshold", .5))
            if score >= threshold:
                band, color, signal = "Higher model signal", "#FF5A63", "The model found a higher fake-risk signal. Pause and verify the employer independently."
            elif score < .25:
                band, color, signal = "Lower model signal", "#37C98A", "The model found a lower fake-risk signal. This does not confirm that the offer is genuine."
            else:
                band, color, signal = "Review carefully", "#F1B84B", "The score is below the model cutoff but above the low display band. Verify the details independently."

            st.divider()
            st.subheader("Your screening overview")
            left, right = st.columns([1, 2.2], vertical_alignment="center")
            with left:
                st.metric("Fake-class model score", f"{score:.0%}", delta=band, delta_color="off")
                st.caption(f"Model decision cutoff: {threshold:.3f}")
            with right:
                st.markdown(f"<div class='surface' style='border-left:4px solid {color}'><b style='color:{color}'>{band}</b><br><span>{signal}</span></div>", unsafe_allow_html=True)
                st.markdown(f"<div class='score-track'><div class='score-fill' style='width:{min(max(score*100,0),100):.1f}%;background:{color}'></div></div>", unsafe_allow_html=True)
            st.caption("Color key: green below 25%, amber between 25% and the model cutoff, red at/above the cutoff. These are visual bands for the model score, not calibrated probabilities or verified safety levels.")
            st.caption(f"Model: {bundle.get('model_name', 'trained classifier')}. The score measures similarity to patterns learned from historical EMSCAD labels; it cannot verify facts about this employer.")

            st.markdown("#### ⚑  Wording indicators")
            hits = find_warning_rules(content)
            if hits:
                for hit in hits:
                    st.warning(f"**{hit['rule']}** · matched: “{hit['evidence']}”")
            else:
                st.info("No configured phrase matched. The phrase list is limited; no match does not mean safe.")
            st.caption("Phrase matches are transparent rules, separate from the ML score. They are not a model explanation.")

            st.markdown("#### ✧  What this tool cannot determine")
            ai_col, harm_col = st.columns(2)
            with ai_col:
                st.markdown("<div class='info-card'><h4>✧ AI-written text</h4><p>Not assessed. This project has no AI-authorship detector. Text alone cannot reliably prove who wrote a posting, and a guess could wrongly flag genuine writing.</p></div>", unsafe_allow_html=True)
            with harm_col:
                st.markdown("<div class='info-card'><h4>♡ Physical or lethal danger</h4><p>Not assessed. The model predicts EMSCAD fraud labels; it cannot estimate physical injury or whether a situation is life-threatening. If you face an immediate threat, contact local emergency services.</p></div>", unsafe_allow_html=True)

with tab_languages:
    st.subheader("Hindi, Marathi & Hinglish phrase checks")
    st.warning("Rules only · No multilingual ML model. This checks a small configured phrase list, not meaning or translation.")
    lang = st.selectbox("Phrase set", ["Hindi / Hinglish", "Marathi / Hinglish"])
    multilingual_text = st.text_area("Message or posting", height=200, key="multi", placeholder="Paste a message to check configured phrases…")
    if st.button("⌕  Check phrases", key="check_phrases"):
        hits = find_language_rule_warnings(multilingual_text, lang)
        if hits:
            for hit in hits:
                st.warning(f"⚑  {hit}")
        else:
            st.info("No configured phrase matched. This is not a safety check or translation.")

with tab_guide:
    st.subheader("A quick, safer review")
    st.write("Use OfferCheck as one small part of your own verification.")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("<div class='info-card'><h4>01 · Paste the posting</h4><p>Use the English checker for an English job description. Leave out your own private contact details.</p></div>", unsafe_allow_html=True)
    with c2:
        st.markdown("<div class='info-card'><h4>02 · Read both signals</h4><p>The score comes from the ML model. Wording flags come from a separate, limited phrase list.</p></div>", unsafe_allow_html=True)
    with c3:
        st.markdown("<div class='info-card'><h4>03 · Verify independently</h4><p>Find the employer's official website and contact details yourself. Ask the institution or a trusted person if unsure.</p></div>", unsafe_allow_html=True)
    st.markdown("#### Common warning signs")
    w1, w2 = st.columns(2)
    with w1:
        st.markdown("<div class='surface'>💳 &nbsp; Requests for application, training, or security fees<br><br>⏱️ &nbsp; Pressure to act immediately or guaranteed easy income</div>", unsafe_allow_html=True)
    with w2:
        st.markdown("<div class='surface'>🔐 &nbsp; Requests for OTPs, bank details, or identity documents too early<br><br>✉️ &nbsp; Recruiter contact details that do not match official company channels</div>", unsafe_allow_html=True)
    st.error("Never share an OTP or pay money to obtain a job. A low score is not proof of legitimacy.")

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
    if st.button("◉  Review my choice", key="review_choice"):
        if choice.startswith(safe_prefix):
            st.success(response)
        else:
            st.warning("That choice carries risk. Do not send money, OTPs, or sensitive details under pressure; stop and verify independently.")

with tab_about:
    st.subheader("Model facts & limits")
    st.markdown("""
    - **English model:** TF-IDF with Logistic Regression, trained on EMSCAD.
    - **Language rules:** small Hindi, Marathi, and Hinglish phrase lists; no multilingual model.
    - **AI authorship:** not detected. No authorship model is part of this application.
    - **Physical safety:** not evaluated. The target is fake versus real job-posting labels, not harm severity.
    """)
    st.markdown("#### Held-out EMSCAD evaluation")
    st.write("Validation-selected Logistic Regression with random oversampling on one held-out test split:")
    m1, m2, m3 = st.columns(3)
    m1.metric("Fake-class precision", "85.6%")
    m2.metric("Fake-class recall", "83.6%")
    m3.metric("Fake-class F1", "84.6%")
    st.caption("3,495 test rows including 171 fake examples. Historical English EMSCAD data; this is not external or current scam validation.")
    st.caption("Dataset age, language coverage, labels, and changing scam tactics limit reliability. A model score, a missing warning phrase, or a posting's writing style cannot establish whether an offer is genuine.")

