import streamlit as st
import re
import base64
import pdfplumber
import plotly.graph_objects as go
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline

st.set_page_config(page_title="ResumeIQ", layout="wide", page_icon="⚡")

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;700;800&display=swap');

    * { font-family: 'Syne', sans-serif; }
    code, .mono { font-family: 'Space Mono', monospace; }

    html, body, [data-testid="stAppViewContainer"] {
        background-color: #080b14;
        color: #e2e8f0;
    }
    [data-testid="stAppViewContainer"] {
        background: #080b14;
        background-image:
            radial-gradient(ellipse at 20% 20%, rgba(0,200,255,0.06) 0%, transparent 60%),
            radial-gradient(ellipse at 80% 80%, rgba(120,80,255,0.07) 0%, transparent 60%);
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] { background: #0d1120; }

    .hero-title {
        font-family: 'Syne', sans-serif;
        font-size: 3.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #00c6ff 0%, #7c4fff 60%, #ff6bcb 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        letter-spacing: -1px;
        line-height: 1.1;
        margin-bottom: 0.2rem;
    }
    .hero-sub {
        color: #64748b;
        font-size: 1rem;
        font-family: 'Space Mono', monospace;
        letter-spacing: 0.05em;
        margin-bottom: 2rem;
    }
    .glass-card {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        backdrop-filter: blur(10px);
    }
    .skill-tag {
        display: inline-block;
        background: linear-gradient(135deg, rgba(0,198,255,0.15), rgba(124,79,255,0.15));
        border: 1px solid rgba(0,198,255,0.3);
        color: #00c6ff;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        margin: 3px;
        font-family: 'Space Mono', monospace;
    }
    .match-tag {
        display: inline-block;
        background: linear-gradient(135deg, rgba(0,255,150,0.15), rgba(0,198,100,0.1));
        border: 1px solid rgba(0,255,150,0.3);
        color: #00ff96;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        margin: 3px;
        font-family: 'Space Mono', monospace;
    }
    .section-label {
        font-size: 0.7rem;
        font-family: 'Space Mono', monospace;
        letter-spacing: 0.15em;
        text-transform: uppercase;
        color: #64748b;
        margin-bottom: 0.5rem;
    }
    .pts-badge-gold {
        background: linear-gradient(135deg, #f6d365, #fda085);
        color: #1a0a00;
        padding: 4px 14px;
        border-radius: 20px;
        font-weight: 700;
        font-family: 'Space Mono', monospace;
        font-size: 0.85rem;
        display: inline-block;
    }
    .pts-badge-silver {
        background: linear-gradient(135deg, #a8edea, #7c4fff);
        color: #fff;
        padding: 4px 14px;
        border-radius: 20px;
        font-weight: 700;
        font-family: 'Space Mono', monospace;
        font-size: 0.85rem;
        display: inline-block;
    }
    .pts-badge-rest {
        background: rgba(255,255,255,0.08);
        color: #94a3b8;
        padding: 4px 14px;
        border-radius: 20px;
        font-weight: 700;
        font-family: 'Space Mono', monospace;
        font-size: 0.85rem;
        display: inline-block;
    }
    .candidate-name {
        font-family: 'Syne', sans-serif;
        font-size: 1.15rem;
        font-weight: 700;
        color: #e2e8f0;
        margin-bottom: 2px;
    }
    .candidate-file {
        font-family: 'Space Mono', monospace;
        font-size: 0.7rem;
        color: #64748b;
        margin-bottom: 1rem;
    }
    .stButton>button {
        background: linear-gradient(135deg, #00c6ff, #7c4fff) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        font-family: 'Syne', sans-serif !important;
        font-weight: 700 !important;
        font-size: 1rem !important;
        padding: 0.6em 1.5em !important;
        transition: opacity 0.2s !important;
        letter-spacing: 0.03em !important;
    }
    .stButton>button:hover { opacity: 0.85 !important; }
    .stTextInput>div>div>input, .stTextArea textarea {
        background: rgba(255,255,255,0.04) !important;
        border: 1px solid rgba(255,255,255,0.1) !important;
        border-radius: 10px !important;
        color: #e2e8f0 !important;
        font-family: 'Space Mono', monospace !important;
    }
    .stTextInput>div>div>input:focus, .stTextArea textarea:focus {
        border-color: #00c6ff !important;
        box-shadow: 0 0 0 2px rgba(0,198,255,0.15) !important;
    }
    [data-testid="stFileUploader"] {
        background: rgba(255,255,255,0.03) !important;
        border: 1px dashed rgba(0,198,255,0.3) !important;
        border-radius: 14px !important;
        padding: 1rem !important;
    }
    .streamlit-expanderHeader {
        background: rgba(255,255,255,0.03) !important;
        border: 1px solid rgba(255,255,255,0.07) !important;
        border-radius: 12px !important;
        color: #e2e8f0 !important;
        font-family: 'Syne', sans-serif !important;
        font-weight: 600 !important;
    }
    .stProgress > div > div {
        background: linear-gradient(90deg, #00c6ff, #7c4fff) !important;
        border-radius: 10px !important;
    }
    .stProgress > div {
        background: rgba(255,255,255,0.06) !important;
        border-radius: 10px !important;
    }
    div[data-testid="stHorizontalBlock"] { gap: 1rem; }
    .divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(0,198,255,0.3), transparent);
        margin: 2rem 0;
    }
    .pdf-toolbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.75rem 1rem;
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(0,198,255,0.15);
        border-bottom: none;
        border-radius: 12px 12px 0 0;
    }
    .pdf-toolbar-title {
        font-family: 'Space Mono', monospace;
        font-size: 0.75rem;
        color: #64748b;
    }
    .pdf-download-btn {
        font-family: 'Space Mono', monospace;
        font-size: 0.75rem;
        color: #00c6ff;
        text-decoration: none;
        border: 1px solid rgba(0,198,255,0.3);
        padding: 5px 14px;
        border-radius: 8px;
        background: rgba(0,198,255,0.08);
        transition: all 0.2s;
    }
    .pdf-download-btn:hover {
        background: rgba(0,198,255,0.18);
        color: #00c6ff;
    }
    </style>
""", unsafe_allow_html=True)


# ── Load Model ──
@st.cache_resource
def load_model():
    model_path = "resume_model"
    tok = AutoTokenizer.from_pretrained(model_path)
    mdl = AutoModelForTokenClassification.from_pretrained(model_path)
    return pipeline("ner", model=mdl, tokenizer=tok)


nlp = load_model()

valid_skills = sorted([
    "python", "java", "sql", "machine learning", "deep learning",
    "data analysis", "excel", "tableau", "power bi",
    "html", "css", "javascript", "react",
    "communication", "teamwork", "leadership",
    "c", "c++", "git", "github", "php"
], key=len, reverse=True)

# ── Hero ──
st.markdown('<div class="hero-title">⚡ ResumeIQ</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">// AI-powered resume skill extractor & job matcher</div>', unsafe_allow_html=True)
st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# ── Upload ──
st.markdown("### 📂 Upload Resumes")
st.markdown('<div class="section-label">PDF only · max 5 files</div>', unsafe_allow_html=True)
uploaded_files = st.file_uploader(
    "",
    type=["pdf"],
    accept_multiple_files=True,
    label_visibility="collapsed"
)
if uploaded_files and len(uploaded_files) > 5:
    st.warning("Maximum 5 resumes allowed. Only first 5 will be used.")
    uploaded_files = uploaded_files[:5]

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# ── Skill Boxes ──
st.markdown("### 🎯 Job Skills & Weights")
st.markdown('<div class="section-label">First skill = 40pts · Second = 30pts · Additional = 10pts each</div>', unsafe_allow_html=True)

if "skill_boxes" not in st.session_state:
    st.session_state.skill_boxes = [
        {"skill": "", "points": 40},
        {"skill": "", "points": 30},
    ]


def add_skill_box():
    st.session_state.skill_boxes.append({"skill": "", "points": 10})


def remove_skill_box(index):
    st.session_state.skill_boxes.pop(index)


for i, box in enumerate(st.session_state.skill_boxes):
    col1, col2, col3 = st.columns([5, 2, 1])
    with col1:
        st.session_state.skill_boxes[i]["skill"] = st.text_input(
            f"Skill {i+1}",
            value=box["skill"],
            key=f"skill_{i}",
            placeholder=f"e.g. {'python' if i==0 else 'machine learning' if i==1 else 'sql'}"
        )
    with col2:
        if i == 0:
            st.markdown(
                f'<div style="margin-top:28px"><span class="pts-badge-gold">⭐ {box["points"]} pts</span></div>',
                unsafe_allow_html=True
            )
        elif i == 1:
            st.markdown(
                f'<div style="margin-top:28px"><span class="pts-badge-silver">✦ {box["points"]} pts</span></div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'<div style="margin-top:28px"><span class="pts-badge-rest">· {box["points"]} pts</span></div>',
                unsafe_allow_html=True
            )
    with col3:
        if i >= 2:
            st.markdown('<div style="margin-top:24px">', unsafe_allow_html=True)
            if st.button("✕", key=f"remove_{i}"):
                remove_skill_box(i)
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
col_add, col_info = st.columns([2, 5])
with col_add:
    if len(st.session_state.skill_boxes) < 10:
        if st.button("＋ Add Skill  (+10 pts)"):
            add_skill_box()
            st.rerun()

total_pts = sum(b["points"] for b in st.session_state.skill_boxes)
with col_info:
    st.markdown(
        f'<div style="margin-top:8px; font-family:Space Mono,monospace; color:#64748b; font-size:0.85rem;">'
        f'Total allocated: <span style="color:#00c6ff; font-weight:700;">{total_pts} pts</span> '
        f'· score scaled proportionally to 100'
        f'</div>',
        unsafe_allow_html=True
    )

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)


# ── Helper Functions ──
def extract_text(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            text += page.extract_text() or ""
    return text


def extract_candidate_name(text):
    lines = [l.strip() for l in text.split('\n') if l.strip()]
    skip_words = [
        "resume", "curriculum", "vitae", "cv", "profile", "summary",
        "objective", "engineer", "developer", "manager", "analyst",
        "designer", "consultant", "specialist", "lead", "senior",
        "junior", "intern", "contact", "email", "phone", "address"
    ]
    for line in lines[:6]:
        words = line.split()
        if 2 <= len(words) <= 4:
            if all(w[0].isupper() for w in words if w.isalpha() and len(w) > 1):
                if not any(sw in line.lower() for sw in skip_words):
                    if not any(ch.isdigit() for ch in line):
                        if '@' not in line and 'http' not in line:
                            return line.strip()
    return "Unknown Candidate"


def extract_resume_skills(text):
    results = nlp(text)
    skills = []
    current_skill = ""
    for r in results:
        if "SKILL" in r["entity"]:
            word = r["word"].replace("##", "")
            if r["entity"].startswith("B"):
                if current_skill:
                    skills.append(current_skill)
                current_skill = word
            else:
                current_skill += " " + word
    if current_skill:
        skills.append(current_skill)

    filtered = []
    for skill in skills:
        skill = skill.lower().strip()
        for valid in valid_skills:
            if re.search(r'(?<![a-zA-Z])' + re.escape(valid) + r'(?![a-zA-Z+])', skill):
                filtered.append(valid)
    return list(set(filtered))


def calculate_weighted_score(resume_skills, skill_boxes):
    score = 0
    matched = []
    resume_set = set(resume_skills)
    total_possible = sum(b["points"] for b in skill_boxes if b["skill"].strip())

    for box in skill_boxes:
        skill = box["skill"].lower().strip()
        points = box["points"]
        if not skill:
            continue
        for rs in resume_set:
            if re.search(r'(?<![a-zA-Z])' + re.escape(skill) + r'(?![a-zA-Z+])', rs):
                score += points
                matched.append(skill)
                break
        if skill in resume_set and skill not in matched:
            score += points
            matched.append(skill)

    final_score = round((score / total_possible) * 100) if total_possible > 0 else 0
    return min(final_score, 100), list(set(matched))


# ── Init session state ──
if "show_pdf" not in st.session_state:
    st.session_state.show_pdf = {}
if "results_list" not in st.session_state:
    st.session_state.results_list = []

# ── Analyze Button ──
col_btn, _ = st.columns([2, 8])
with col_btn:
    analyze = st.button("🔍 Analyze Resumes")

if analyze:
    if not uploaded_files:
        st.warning("Please upload at least one resume.")
    else:
        skill_boxes = [b for b in st.session_state.skill_boxes if b["skill"].strip()]
        if not skill_boxes:
            st.warning("Please enter at least one job skill.")
        else:
            with st.spinner("Analyzing resumes..."):
                results_list = []
                for f in uploaded_files:
                    f.seek(0)
                    file_bytes = f.read()
                    f.seek(0)
                    resume_text = extract_text(f)
                    candidate_name = extract_candidate_name(resume_text)
                    resume_skills = extract_resume_skills(resume_text)
                    score, matched = calculate_weighted_score(resume_skills, skill_boxes)
                    results_list.append({
                        "filename": f.name,
                        "name": candidate_name,
                        "skills": resume_skills,
                        "matched": matched,
                        "score": score,
                        "bytes": file_bytes
                    })
                results_list.sort(key=lambda x: x["score"], reverse=True)

            # Store results in session state and reset pdf toggles
            st.session_state.results_list = results_list
            st.session_state.show_pdf = {}

# ── Render results from session state ──
if st.session_state.results_list:
    results_list = st.session_state.results_list

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── Vertical Bar Chart Rankings ──
    st.markdown("### 🏅 Rankings")

    medals = ["🥇", "🥈", "🥉", "4️⃣", "5️⃣"]
    bar_colors = ["#ffd700", "#00c6ff", "#cd7f32", "#64748b", "#334155"]

    x_labels = [
        f"{medals[i]} {res['name']}<br><span style='font-size:10px'>{res['filename']}</span>"
        for i, res in enumerate(results_list)
    ]
    scores = [res["score"] for res in results_list]
    colors = [bar_colors[i] for i in range(len(results_list))]

    fig = go.Figure()
    for i, (label, score) in enumerate(zip(x_labels, scores)):
        fig.add_trace(go.Bar(
            x=[label],
            y=[score],
            marker=dict(
                color=colors[i],
                line=dict(width=0),
                opacity=0.9,
            ),
            text=[f"{score}"],
            textposition="outside",
            textfont=dict(family="Space Mono", size=14, color=colors[i]),
            width=0.45,
            showlegend=False,
        ))

    fig.update_layout(
        paper_bgcolor="#080b14",
        plot_bgcolor="rgba(255,255,255,0.02)",
        font=dict(family="Syne, sans-serif", color="#e2e8f0"),
        yaxis=dict(
            range=[0, 115],
            tickvals=[0, 25, 50, 75, 100],
            gridcolor="rgba(255,255,255,0.05)",
            tickfont=dict(family="Space Mono", size=11, color="#475569"),
            title=dict(text="Score / 100", font=dict(size=11, color="#475569")),
            zeroline=False,
        ),
        xaxis=dict(
            tickfont=dict(family="Syne", size=12, color="#e2e8f0"),
            tickangle=0,
            showgrid=False,
        ),
        margin=dict(t=60, b=20, l=50, r=20),
        height=380,
        bargap=0.3,
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── Detailed Results ──
    st.markdown("### 📄 Detailed Results")

    for i, res in enumerate(results_list):
        with st.expander(
            f"{medals[i]}  {res['name']}  ({res['filename']})  —  {res['score']} / 100",
            expanded=True
        ):
            st.markdown(
                f'<div class="candidate-name">👤 {res["name"]}</div>'
                f'<div class="candidate-file">📄 {res["filename"]}</div>',
                unsafe_allow_html=True
            )

            c1, c2 = st.columns(2)
            with c1:
                st.markdown('<div class="section-label">Resume Skills</div>', unsafe_allow_html=True)
                if res["skills"]:
                    tags = "".join([f'<span class="skill-tag">{s}</span>' for s in res["skills"]])
                    st.markdown(f'<div class="glass-card">{tags}</div>', unsafe_allow_html=True)
                else:
                    st.markdown(
                        '<div class="glass-card" style="color:#64748b;">No skills detected</div>',
                        unsafe_allow_html=True
                    )

            with c2:
                st.markdown('<div class="section-label">Matched Job Skills</div>', unsafe_allow_html=True)
                if res["matched"]:
                    tags = "".join([f'<span class="match-tag">{s}</span>' for s in res["matched"]])
                    st.markdown(f'<div class="glass-card">{tags}</div>', unsafe_allow_html=True)
                else:
                    st.markdown(
                        '<div class="glass-card" style="color:#64748b;">No matches found</div>',
                        unsafe_allow_html=True
                    )

                st.markdown('<div class="section-label" style="margin-top:1rem;">Match Score</div>', unsafe_allow_html=True)
                st.progress(int(res["score"]))
                st.markdown(
                    f'<div style="font-family:Space Mono,monospace; font-size:1.5rem; font-weight:800; '
                    f'background:linear-gradient(135deg,#00c6ff,#7c4fff); -webkit-background-clip:text; '
                    f'-webkit-text-fill-color:transparent; background-clip:text;">'
                    f'{res["score"]} / 100</div>',
                    unsafe_allow_html=True
                )

            # ── PDF Toggle Button ──
            st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

            pdf_key = f"pdf_{i}"
            is_visible = st.session_state.show_pdf.get(pdf_key, False)
            btn_label = "🙈 Hide Resume" if is_visible else "👁️ View Resume"

            if st.button(btn_label, key=f"toggle_pdf_{i}"):
                st.session_state.show_pdf[pdf_key] = not is_visible
                st.rerun()

            # ── PDF Viewer (only when toggled on) ──
            if st.session_state.show_pdf.get(pdf_key, False):
                b64 = base64.b64encode(res["bytes"]).decode("utf-8")
                st.markdown(
                    f'<div class="pdf-toolbar">'
                    f'<span class="pdf-toolbar-title">📄 {res["filename"]}</span>'
                    f'<a class="pdf-download-btn" href="data:application/pdf;base64,{b64}" '
                    f'download="{res["filename"]}">⬇ Download Resume</a>'
                    f'</div>'
                    f'<iframe src="data:application/pdf;base64,{b64}" '
                    f'width="100%" height="650px" '
                    f'style="border:1px solid rgba(0,198,255,0.15); '
                    f'border-radius:0 0 12px 12px; display:block;"></iframe>',
                    unsafe_allow_html=True
                )