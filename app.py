from pathlib import Path

import joblib
import plotly.graph_objects as go
import streamlit as st

from src.ai_text_detector import load_ai_detector, score_ai_writing
from src.pipeline import clean_text
from src.physical_safety import PHYSICAL_SAFETY_RULES, find_physical_safety_warnings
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


@st.cache_resource(show_spinner=False)
def load_ai_model():
    return load_ai_detector()


def show_donut(title: str, labels: list[str], values: list[float], colors: list[str]):
    fig = go.Figure(data=[go.Pie(
        labels=labels, values=values, hole=.64, sort=False,
        marker={"colors": colors, "line": {"color": panel, "width": 3}},
        texttemplate="%{percent}", textposition="inside",
        hovertemplate="%{label}: %{value}<br>Chart share: %{percent}<extra></extra>",
        textfont={"color": fg, "size": 11},
    )])
    fig.update_layout(
        height=250, margin={"l": 0, "r": 0, "t": 8, "b": 8},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={"color": fg, "size": 10},
        legend={"orientation": "h", "y": -.08, "x": .5, "xanchor": "center"},
        annotations=[{"text": title.replace("\n", "<br>"), "x": .5, "y": .5,
                      "showarrow": False, "font": {"color": fg, "size": 10}}],
    )
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False},
                    key=f"donut-{title.replace(chr(10), '-')}")


theme_col, install_col = st.columns([3, 1], vertical_alignment="center")
with theme_col:
    theme = st.radio("Appearance", ["Dark", "Light"], horizontal=True, index=0, key="appearance")
if not st.session_state.get("hide_install_option", False):
    with install_col:
        with st.popover("⬇  Install app"):
            st.markdown("### Keep OfferCheck close")
            st.caption("OfferCheck is a website, so your browser adds a home-screen shortcut or app window. An internet connection is required.")
            st.markdown("**iPhone / iPad**\n\nOpen the browser’s Share menu, then choose **Add to Home Screen**.")
            st.markdown("**Android**\n\nOpen the browser menu (⋮), then choose **Add to Home screen** or **Install app** if shown.")
            st.markdown("**Desktop**\n\nUse the browser menu to **Install app** if available, or bookmark this page.")
            st.caption("The wording can vary by browser. OfferCheck does not install software or work offline.")
            if st.button("✓  I’ve added it — hide this option", key="hide_install_option_button"):
                st.session_state["hide_install_option"] = True
                st.rerun()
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
    [data-testid="stAppViewContainer"] {{background:{bg}; background-image:
       radial-gradient(1px 1px at 24px 32px, color-mix(in srgb, {accent} 72%, transparent) 50%, transparent 100%),
       radial-gradient(1px 1px at 140px 170px, color-mix(in srgb, {warm} 70%, transparent) 50%, transparent 100%),
       radial-gradient(1px 1px at 285px 80px, color-mix(in srgb, {accent} 65%, transparent) 50%, transparent 100%),
       radial-gradient(ellipse at 88% 8%, color-mix(in srgb, {accent2} 20%, transparent), transparent 34%),
       radial-gradient(ellipse at 8% 58%, color-mix(in srgb, {warm} 10%, transparent), transparent 28%);
       background-size:360px 280px, 420px 340px, 510px 390px, 100% 100%, 100% 100%; background-attachment:fixed;}}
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
    .solar-system {{position:relative; width:156px; height:122px; margin:0 auto .4rem; perspective:700px; transform-style:preserve-3d;}}
    .sun {{position:absolute; width:26px; height:26px; left:65px; top:47px; z-index:4; border-radius:50%;
       background:radial-gradient(circle at 32% 28%, #FFF7C7 0 8%, #FFE18A 18%, #F2A65A 54%, #B65A8C 100%);
       box-shadow:0 0 12px #F6BB74, 0 0 28px color-mix(in srgb, {warm} 75%, transparent), 0 0 45px color-mix(in srgb, {accent2} 45%, transparent);}}
    .solar-orbit {{position:absolute; left:50%; top:50%; border:1px solid color-mix(in srgb, {accent} 46%, transparent);
       border-radius:50%; transform-style:preserve-3d; transform:translate(-50%,-50%) rotateX(66deg) rotateZ(-20deg);}}
    .orbit-one {{width:58px; height:38px; animation:orbitOne 9s linear infinite;}}
    .orbit-two {{width:96px; height:64px; animation:orbitTwo 15s linear infinite;}}
    .orbit-three {{width:139px; height:91px; animation:orbitThree 22s linear infinite;}}
    .planet {{position:absolute; display:block; border-radius:50%; top:50%; left:100%; transform:translate(-50%,-50%);
       box-shadow:inset -3px -3px 5px rgba(20,8,35,.55), inset 2px 2px 4px rgba(255,255,255,.7), 0 0 9px color-mix(in srgb, {accent} 40%, transparent); cursor:pointer;}}
    .planet:after {{content:attr(data-label); position:absolute; left:50%; top:-22px; transform:translate(-50%,-3px);
       padding:2px 5px; white-space:nowrap; border:1px solid {line}; background:{panel}; color:{fg};
       font:9px 'Courier New',monospace; letter-spacing:.04em; opacity:0; transition:opacity .18s ease, transform .18s ease; pointer-events:none;}}
    .planet:hover {{filter:brightness(1.25); box-shadow:0 0 15px color-mix(in srgb, {accent} 80%, transparent);}}
    .planet:hover:after {{opacity:1; transform:translate(-50%,0);}}
    .planet-a {{width:7px;height:7px;background:linear-gradient(135deg,#F8D59B,#B96C58);}}
    .planet-b {{width:10px;height:10px;background:linear-gradient(135deg,#E9C7FF,#A36BCA);}}
    .planet-c {{width:13px;height:13px;background:linear-gradient(135deg,#B8E3FF,#4D79C7);}}
    .planet-c:before {{content:"";position:absolute;inset:-3px -7px;border:1px solid color-mix(in srgb, {warm} 78%, transparent);border-radius:50%;transform:rotate(-18deg);}}
    @keyframes orbitOne {{from {{transform:translate(-50%,-50%) rotateX(66deg) rotateZ(-20deg);}} to {{transform:translate(-50%,-50%) rotateX(66deg) rotateZ(340deg);}}}}
    @keyframes orbitTwo {{from {{transform:translate(-50%,-50%) rotateX(66deg) rotateZ(22deg);}} to {{transform:translate(-50%,-50%) rotateX(66deg) rotateZ(382deg);}}}}
    @keyframes orbitThree {{from {{transform:translate(-50%,-50%) rotateX(66deg) rotateZ(-45deg);}} to {{transform:translate(-50%,-50%) rotateX(66deg) rotateZ(315deg);}}}}
    .eyebrow {{font: .72rem 'Courier New',monospace; letter-spacing:.16em; text-transform:uppercase; color:{warm}; font-weight:700;}}
    .hero h1 {{font: 3rem Georgia,serif; letter-spacing:-.06em; margin:.35rem 0 .25rem; color:{fg};}}
    .wordmark-slash {{color:{warm}; font-weight:400; padding:0 .08em;}}
    .hero p {{font-size:1rem; color:{muted}; max-width:650px; margin:0;}}
    .badge {{display:inline-flex; align-items:center; border:1px solid {line}; padding:.34rem .55rem;
       color:{muted}; font: .73rem 'Courier New',monospace; margin:.9rem .35rem 0 0; background:{panel2};}}
    .surface {{border:1px solid {line}; border-left:3px solid {warm}; border-radius:3px; background:linear-gradient(145deg, {panel}, {panel2}); padding:1rem 1.15rem; box-shadow:3px 3px 0 color-mix(in srgb, {accent2} 14%, {bg}); transition:transform .18s ease, box-shadow .18s ease, border-color .18s ease;}}
    .info-card {{height:100%; border:1px solid {line}; border-top:2px solid {accent}; border-radius:3px; background:linear-gradient(145deg, {panel}, {panel2}); padding:1rem 1.05rem; box-shadow:3px 3px 0 color-mix(in srgb, {accent2} 14%, {bg}); transition:transform .18s ease, box-shadow .18s ease, border-color .18s ease;}}
    .surface:hover, .info-card:hover {{transform:translateY(-3px); border-color:{accent}; box-shadow:5px 6px 0 color-mix(in srgb, {accent2} 22%, {bg});}}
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
    div[data-testid="stTabs"] button {{font-weight:600; font-family:'Courier New',monospace; font-size:.82rem; transition:transform .16s ease, color .16s ease;}}
    div[data-testid="stTabs"] button:hover {{transform:translateY(-4px) scale(1.025); color:{accent} !important;
       background:{panel2} !important; box-shadow:0 7px 14px color-mix(in srgb, {accent2} 28%, transparent); z-index:3;}}
    div[data-testid="stTabs"] [aria-selected="true"] {{color:{accent} !important;}}
    div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{background-color:{accent} !important;}}
    div[data-testid="stRadio"] input[type="radio"] {{accent-color:{accent} !important;}}
    [data-baseweb="menu"] [role="option"], [role="option"] {{position:relative; transition:transform .18s ease, background-color .18s ease, border-color .18s ease, box-shadow .18s ease; border-left:2px solid transparent;}}
    [data-baseweb="menu"] [role="option"]:hover, [role="option"]:hover,
    [data-baseweb="menu"] [role="option"]:focus {{transform:translateY(-3px) translateX(3px) scale(1.015); background:{panel2} !important;
       border-left-color:{accent}; box-shadow:0 6px 14px color-mix(in srgb, {accent2} 28%, transparent); z-index:4;}}
    [data-testid="stRadio"] label {{display:inline-flex; position:relative; padding:.2rem .35rem; border:1px solid transparent; border-radius:5px; transition:transform .18s ease, color .18s ease, background-color .18s ease, box-shadow .18s ease;}}
    [data-testid="stRadio"] label:hover {{transform:translateY(-4px) scale(1.025); color:{accent} !important; background:{panel2};
       border-color:{line}; box-shadow:0 6px 14px color-mix(in srgb, {accent2} 26%, transparent); z-index:3;}}
    .stButton > button {{transition:transform .18s ease, box-shadow .18s ease, border-color .18s ease;}}
    .stButton > button:hover {{transform:translateY(-4px) scale(1.02); box-shadow:0 7px 16px color-mix(in srgb, {accent2} 35%, transparent); border-color:{accent} !important;}}
    textarea, input:not([type="radio"]), [data-baseweb="select"] > div {{
       background:{panel} !important; color:{fg} !important; border-color:{line} !important; border-radius:3px !important;}}
    textarea::placeholder, input::placeholder {{color:{muted} !important; opacity:.85;}}
    @media (prefers-reduced-motion: reduce) {{.solar-orbit {{animation:none;}} .surface, .info-card, div[data-testid="stTabs"] button {{transition:none;}}}}
    @media (max-width:680px) {{
       .block-container {{padding:1rem .85rem 3rem;}}
       .hero {{flex-direction:column; gap:.6rem; padding:1.15rem;}}
       .hero-mark {{width:100%; min-width:0; flex-direction:row; align-items:center; justify-content:flex-start; gap:.8rem; border-left:0; border-top:1px solid {line}; padding:.4rem 0 0;}}
       .hero-mark strong {{font-size:1.9rem; margin:0;}}
       .hero h1 {{font-size:2.35rem;}}
       .hero p {{font-size:.95rem;}}
       .solar-system {{width:130px; height:108px; transform:scale(.84); transform-origin:center; margin:-.2rem 0;}}
       div[data-testid="stTabs"] [role="tablist"] {{gap:.25rem; overflow-x:auto; scrollbar-width:thin;}}
       div[data-testid="stTabs"] button {{flex:0 0 auto; white-space:nowrap; font-size:.74rem; padding:.45rem .55rem;}}
       div[data-testid="stHorizontalBlock"] {{flex-wrap:wrap; gap:.65rem;}}
       div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {{flex:1 1 100% !important; min-width:100% !important;}}
       [data-testid="stMetric"] {{padding:.8rem;}}
       .badge {{font-size:.64rem; padding:.3rem .4rem; margin-top:.55rem;}}
       .surface, .info-card {{padding:.85rem;}}
    }}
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
    <div class="hero-mark"><div class="solar-system" aria-label="Decorative animated solar system">
    <div class="sun"></div><div class="solar-orbit orbit-one"><span class="planet planet-a" data-label="Mercury"></span></div>
    <div class="solar-orbit orbit-two"><span class="planet planet-b" data-label="Venus"></span></div>
    <div class="solar-orbit orbit-three"><span class="planet planet-c" data-label="Earth"></span></div>
    </div><strong>01</strong>JOB OFFER<br>FIELD NOTES</div></div>""",
    unsafe_allow_html=True,
)
st.caption("An extra pair of eyes on the wording. It cannot verify an employer or certify an offer as genuine.")

tab_check, tab_languages, tab_guide, tab_extra, tab_practice, tab_about = st.tabs(
    ["⌕  Check offer", "文  Language rules", "✦  Safety guide", "◎  Extra checks", "◉  Practice", "ⓘ  About"]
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
            left, chart, right = st.columns([.9, 1.15, 2.2], vertical_alignment="center")
            with left:
                st.metric("Fake-class model score", f"{score:.0%}", delta=band, delta_color="off")
                st.caption(f"Model decision cutoff: {threshold:.3f}")
            with chart:
                show_donut("CLASS\nSCORES", ["Fake class", "Other class"],
                           [score * 100, (1 - score) * 100], ["#FF5A63", "#8A8494"])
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

with tab_extra:
    st.subheader("Extra text checks")
    check_type = st.radio(
        "Choose a check", ["AI-writing signal", "Physical-safety wording"],
        horizontal=True, key="extra_check_type",
    )
    extra_text = st.text_area(
        "Text to review", height=210, key="extra_check_text",
        placeholder="Paste text to review…", label_visibility="collapsed",
    )
    if check_type == "AI-writing signal":
        st.info("Experimental English-only classifier. First use downloads about 269 MB of model weights; scoring then runs inside this app.")
        if st.button("◎  Check writing signal", key="check_ai_writing"):
            if not extra_text.strip():
                st.warning("Paste some text first.")
            else:
                try:
                    with st.spinner("Loading the local detector and analyzing text…"):
                        result = score_ai_writing(extra_text, load_ai_model())
                    score = float(result["ai_score"])
                    st.markdown("#### AI-writing model signal")
                    a, b = st.columns([1, 1.4], vertical_alignment="center")
                    with a:
                        st.metric("AI-class model score", f"{score:.0%}", delta=str(result["interpretation"]), delta_color="off")
                        st.caption(f"{result['word_count']} words · {result['segments']} overlapping model segments")
                    with b:
                        show_donut("MODEL\nSCORES", ["AI-class score", "Human-class score"],
                                   [score * 100, float(result["human_score"]) * 100], ["#C48BFF", "#66D5B3"])
                    st.caption("This chart splits the model’s two class scores. It is not a percentage of words written by AI, proof of authorship, or a reliable verdict. Short, edited, translated, and non-English text can be misclassified.")
                    st.warning("Do not use this experimental signal to accuse someone or make a hiring, academic, or other consequential decision.")
                except Exception as exc:
                    st.error(f"The AI-writing model could not run: {exc}")
                    st.caption("The other OfferCheck tools do not depend on this model.")
    else:
        st.warning("Transparent phrase rules only. These cues do not determine whether a person or job site is physically dangerous.")
        if st.button("⚑  Check physical-safety wording", key="check_physical_safety"):
            hits = find_physical_safety_warnings(extra_text)
            matched = len(hits)
            total_rules = len(PHYSICAL_SAFETY_RULES)
            no_match = total_rules - matched
            c1, c2 = st.columns([1.15, 1], vertical_alignment="center")
            with c1:
                show_donut("RULE\nCOVERAGE", ["Categories matched", "No rule match · not clear"],
                           [matched, no_match], ["#FF5A63", "#817B8A"])
            with c2:
                st.metric("Configured categories matched", f"{matched} / {total_rules}")
                st.caption("This counts phrase-rule categories, not probability or severity.")
            if hits:
                st.error("Possible physical-safety wording found. Pause, verify independently, and seek trusted help if worried.")
                for hit in hits:
                    st.warning(f"**{hit['category']}** · matched text: “{hit['evidence']}”")
            else:
                st.info("No configured physical-safety phrase matched. That does not mean the work or location is safe.")
            st.caption("If someone is in immediate danger, contact local emergency services. This text checker cannot assess an actual emergency.")

            st.markdown("#### ✧  What this tool cannot determine")
            ai_col, harm_col = st.columns(2)
            with ai_col:
                st.markdown("<div class='info-card'><h4>✧ AI-writing signal</h4><p>An experimental English classifier is available under Extra checks. It can be wrong and does not prove authorship; never use it to accuse someone or make a consequential decision.</p></div>", unsafe_allow_html=True)
            with harm_col:
                st.markdown("<div class='info-card'><h4>♡ Physical-safety wording</h4><p>The Extra checks tab can flag a few explicit phrases. It does not assess real-world danger, lethality, injury severity, or whether a location is safe. Contact local emergency services for immediate danger.</p></div>", unsafe_allow_html=True)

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
    - **AI-writing signal:** an experimental English classifier is available under Extra text checks. Its class scores can be wrong and do not prove authorship.
    - **Physical-safety wording:** transparent phrase rules are available under Extra text checks. They cannot estimate real-world danger or injury severity.
    """)
    st.markdown("#### Held-out EMSCAD evaluation")
    st.write("Validation-selected Logistic Regression with random oversampling on one held-out test split:")
    m1, m2, m3 = st.columns(3)
    m1.metric("Fake-class precision", "85.6%")
    m2.metric("Fake-class recall", "83.6%")
    m3.metric("Fake-class F1", "84.6%")
    st.caption("3,495 test rows including 171 fake examples. Historical English EMSCAD data; this is not external or current scam validation.")
    st.caption("Dataset age, language coverage, labels, and changing scam tactics limit reliability. A model score, a missing warning phrase, or a posting's writing style cannot establish whether an offer is genuine.")

