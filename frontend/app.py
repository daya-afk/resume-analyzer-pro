"""
AI Resume Analyzer & Job Suggester - Streamlit frontend.
Talks to the Django REST backend (default http://localhost:8000/api).
"""
import html
import os

import pandas as pd
import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000/api").rstrip("/")

st.set_page_config(page_title="AI Resume Analyzer & Job Suggester", page_icon="📄", layout="wide")

# ───────────────────────── Styling (Fraunces + warm tokens) ─────────────────────────
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600;9..144,700&display=swap');
:root{
  --bg:#FAF7F2; --surface:#FFFFFF; --sunken:#F1EBE1; --ink:#2B2622; --muted:#7A6F66;
  --line:#E8E0D5; --accent:#B4532A; --accent-soft:#F6E3D8; --good:#4F7A4A; --warn:#C98A1B; --bad:#B0382B;
}
html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea {
  font-family:'Fraunces', Georgia, 'Times New Roman', serif !important;
}
h1,h2,h3,h4 { font-family:'Fraunces', Georgia, serif !important; color:var(--ink); letter-spacing:-0.01em; }
.stApp { background:var(--bg); }
.hero { padding:6px 0 2px; }
.hero h1 { font-size:2.4rem; margin:0; }
.hero p { color:var(--muted); margin:4px 0 0; font-size:1.05rem; }
.card { background:var(--surface); border:1px solid var(--line); border-radius:14px; padding:16px 18px; margin:8px 0; }
.score { background:var(--ink); color:#fff; border-radius:16px; padding:18px; text-align:center; }
.score .num { font-size:3.2rem; font-weight:700; line-height:1; }
.score .lbl { font-size:.85rem; opacity:.8; margin-top:6px; letter-spacing:.06em; text-transform:uppercase; }
.tag { display:inline-block; background:var(--accent-soft); color:var(--accent); border-radius:999px;
       padding:3px 12px; margin:3px 4px 3px 0; font-size:.88rem; }
.tag.gap { background:var(--sunken); color:var(--muted); }
.job { background:var(--surface); border:1px solid var(--line); border-left:4px solid var(--accent);
       border-radius:10px; padding:10px 14px; margin:8px 0; }
.job a { color:var(--accent); text-decoration:none; font-weight:600; }
.badge { display:inline-block; font-size:.75rem; border-radius:6px; padding:2px 8px; margin-left:8px;
         background:var(--sunken); color:var(--muted); vertical-align:middle; }
.badge.claude { background:var(--accent-soft); color:var(--accent); }
.small { color:var(--muted); font-size:.88rem; }
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="hero"><h1>📄 AI Resume Analyzer &amp; Job Suggester</h1>'
    "<p>Upload a resume for an AI review, skill extraction and job matches from four machine-learning models.</p></div>",
    unsafe_allow_html=True,
)
st.divider()


def esc(x) -> str:
    return html.escape(str(x))


def tags(items, cls="") -> str:
    return "".join(f'<span class="tag {cls}">{esc(i)}</span>' for i in items) or '<span class="small">-</span>'


@st.cache_data(ttl=5, show_spinner=False)
def backend_health(url: str):
    try:
        r = requests.get(f"{url}/health/", timeout=3)
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None


# ───────────────────────── Sidebar ─────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    location = st.text_input("Job location", value="India", placeholder="e.g. Bengaluru, India")
    top_n = st.slider("Number of job matches", 3, 10, 5)
    st.divider()

    health = backend_health(BACKEND_URL)
    if health:
        st.success("Backend connected")
        if health.get("claude_configured"):
            st.caption("🤖 Claude AI review: **enabled**")
        else:
            st.caption("🤖 Claude AI review: **off** (local analysis). Add `ANTHROPIC_API_KEY` in `backend/.env`.")
    else:
        st.error("Backend not reachable")
        st.caption(f"Start it with `python manage.py runserver 8000` (expected at {BACKEND_URL}).")

    st.divider()
    st.markdown("**Models used**")
    st.markdown(
        "- Claude (resume review)\n- Multinomial Naive Bayes\n- Logistic Regression\n"
        "- Linear SVM\n- Neural Network (MLP)"
    )
    st.caption("Privacy: resumes are processed in memory and are not stored.")

# ───────────────────────── Upload ─────────────────────────
c_up, c_btn = st.columns([3, 1])
with c_up:
    uploaded = st.file_uploader("Upload your resume", type=["pdf", "docx", "txt"],
                                help="Use a text-based PDF/DOCX/TXT (scanned images need OCR first).")
with c_btn:
    st.markdown("<br>", unsafe_allow_html=True)
    analyze = st.button("🔍 Analyze resume", type="primary")

if analyze:
    if not uploaded:
        st.warning("Please upload a resume first.")
    else:
        with st.spinner("Analyzing your resume…"):
            try:
                resp = requests.post(
                    f"{BACKEND_URL}/analyze/",
                    files={"resume": (uploaded.name, uploaded.getvalue())},
                    data={"location": location, "top_n": top_n},
                    timeout=120,
                )
                if resp.status_code == 200:
                    st.session_state["result"] = resp.json()
                    st.session_state["result_file"] = uploaded.name
                else:
                    try:
                        msg = resp.json().get("error", resp.text)
                    except Exception:
                        msg = resp.text[:300]
                    st.session_state.pop("result", None)
                    st.error(f"❌ {msg}")
            except requests.exceptions.ConnectionError:
                st.error("❌ Cannot reach the backend. Start Django: `python manage.py runserver 8000`.")
            except requests.exceptions.Timeout:
                st.error("❌ The request timed out. Please try again.")
            except Exception as exc:
                st.error(f"❌ Something went wrong: {exc}")

result = st.session_state.get("result")

tab_over, tab_jobs, tab_links, tab_models = st.tabs(
    ["🔎 Resume Review", "💼 Job Matches", "🔗 Job Links", "🧪 Model Test"]
)

# ───────────────────────── Tab 1: review ─────────────────────────
with tab_over:
    if not result:
        st.info("Upload a resume and click **Analyze resume** to begin.")
    else:
        a, stats = result["analysis"], result["stats"]
        if a.get("warning"):
            st.warning(a["warning"])

        c1, c2 = st.columns([1, 3])
        with c1:
            score = int(a.get("score", 0))
            st.markdown(
                f'<div class="score"><div class="num">{score}</div><div class="lbl">Resume score</div></div>',
                unsafe_allow_html=True,
            )
            st.markdown(f"**Level:** `{esc(a.get('experience_level', 'N/A'))}`")
            src = a.get("source", "local")
            badge = f'<span class="badge claude">Claude · {esc(a.get("model", ""))}</span>' if src == "claude" \
                else '<span class="badge">Local analysis</span>'
            st.markdown(badge, unsafe_allow_html=True)
        with c2:
            st.subheader("Professional summary")
            st.markdown(f'<div class="card">{esc(a.get("summary", ""))}</div>', unsafe_allow_html=True)
            m1, m2, m3 = st.columns(3)
            m1.metric("Words", f"{stats['words']:,}")
            m2.metric("Skills detected", stats["skills_detected"])
            m3.metric("Sections", f"{stats['sections_found']}/{stats['sections_total']}")

        cs, cw = st.columns(2)
        with cs:
            st.subheader("✅ Strengths")
            for s in a.get("strengths", []):
                st.markdown(f"- {s}")
        with cw:
            st.subheader("⚠️ Areas to improve")
            for w in a.get("weaknesses", []):
                st.markdown(f"- {w}")

        st.subheader("💡 Suggested improvements")
        for imp in a.get("suggested_improvements", []):
            st.markdown(f"- {imp}")
        if a.get("ats_feedback"):
            st.markdown(f'<div class="card"><b>ATS feedback:</b> {esc(a["ats_feedback"])}</div>', unsafe_allow_html=True)

        st.subheader("🏷️ Skills & keywords")
        st.markdown(f'<div>{tags(result.get("skills", []) or a.get("keywords", []))}</div>', unsafe_allow_html=True)

        st.subheader("Resume sections")
        sec_df = pd.DataFrame(
            [{"Section": k, "Detected": "Yes" if v else "Not detected"} for k, v in result["sections"].items()]
        )
        st.dataframe(sec_df, hide_index=True)

        with st.expander("Extracted text preview"):
            st.text_area("Resume text", result.get("text_preview", ""), height=220, disabled=True)

# ───────────────────────── Tab 2: matches ─────────────────────────
with tab_jobs:
    if not result:
        st.info("Analyze a resume first.")
    else:
        st.write(
            "Match score = required skills found in your resume ÷ total required skills for that job."
        )
        if not result["job_matches"]:
            st.info("No required skills for any job in the catalogue were found in this resume.")
        for m in result["job_matches"]:
            st.markdown(
                f'<div class="card"><b style="font-size:1.1rem">{esc(m["title"])}</b>'
                f'<span class="badge">{esc(m["category"])}</span>'
                f'<span class="badge claude">{m["match_score"]}% match ({m["matched_count"]}/{m["required_count"]})</span>'
                f'<span class="badge">{m["model_votes"]}/4 model votes</span><br>'
                f'<div class="small" style="margin-top:6px">Matched skills</div>{tags(m["matched_skills"])}'
                f'<div class="small" style="margin-top:6px">Skills to learn</div>{tags(m["skills_to_learn"], "gap")}</div>',
                unsafe_allow_html=True,
            )

        df = pd.DataFrame([
            {
                "Job title": m["title"], "Category": m["category"], "Match score": m["match_score"],
                "Matched skills": ", ".join(m["matched_skills"]) or "-",
                "Skills to learn": ", ".join(m["skills_to_learn"]) or "-",
                "ML model votes": m["model_votes"],
            }
            for m in result["job_matches"]
        ])
        st.download_button("⬇️ Download matches as CSV", df.to_csv(index=False).encode("utf-8"),
                           file_name="job_suggestions.csv", mime="text/csv")

        st.subheader("Model predictions")
        st.caption("Each model votes only among the jobs with the highest match score. "
                   "Its unrestricted first choice is shown for comparison.")
        pred_df = pd.DataFrame([
            {
                "Algorithm": p["algorithm"], "Vote": p["predicted_job"], "Model's own first choice": p["own_choice"],
                "Confidence": f'{p["confidence"]}%' if p["confidence"] is not None else "n/a (no probabilities)",
            }
            for p in result["model_predictions"]
        ])
        st.dataframe(pred_df, hide_index=True)
        st.caption("Scores are similarity estimates, not hiring probabilities. The job catalogue is a demo dataset.")

# ───────────────────────── Tab 3: links ─────────────────────────
with tab_links:
    if not result:
        st.info("Analyze a resume first.")
    else:
        st.write(f"Live job searches for your best-fit roles in **{esc(location)}**.")
        t_li, t_in, t_nk = st.tabs(["🔵 LinkedIn", "🔴 Indeed", "🟠 Naukri"])
        for tab, key, label in ((t_li, "linkedin", "LinkedIn"), (t_in, "indeed", "Indeed"), (t_nk, "naukri", "Naukri")):
            with tab:
                for job in result["job_links"].get(key, []):
                    st.markdown(
                        f'<div class="job"><b>{esc(job["role"])}</b> — {esc(job["location"])}<br>'
                        f'<a href="{esc(job["url"])}" target="_blank" rel="noopener">Search on {label} →</a></div>',
                        unsafe_allow_html=True,
                    )

# ───────────────────────── Tab 4: model test ─────────────────────────
with tab_models:
    st.subheader("Test the machine-learning models")
    st.write("Runs 5-fold stratified cross-validation of all four classifiers on the built-in demo dataset.")
    st.warning("The dataset is synthetic. These accuracies demonstrate the software, not real-world job-matching quality.")
    if st.button("▶ Run model test", type="primary"):
        with st.spinner("Training and evaluating models…"):
            try:
                r = requests.get(f"{BACKEND_URL}/evaluate/", timeout=180)
                if r.status_code == 200:
                    st.session_state["metrics"] = r.json()["results"]
                else:
                    st.error(r.json().get("error", "Evaluation failed."))
            except requests.exceptions.ConnectionError:
                st.error("❌ Cannot reach the backend.")
            except Exception as exc:
                st.error(f"❌ {exc}")
    metrics = st.session_state.get("metrics")
    if metrics:
        mdf = pd.DataFrame(metrics).rename(columns={
            "algorithm": "Algorithm", "mean_cv_accuracy": "Mean CV accuracy (%)",
            "std_dev": "Std dev (%)", "folds": "Folds", "samples": "Samples",
        })
        st.dataframe(mdf, hide_index=True)
        st.bar_chart(mdf.set_index("Algorithm")["Mean CV accuracy (%)"])
