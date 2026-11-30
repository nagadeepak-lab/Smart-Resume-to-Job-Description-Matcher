import io
import os
import sys
import json
import requests
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

st.set_page_config(
    page_title="NLP-01 | Smart Resume-to-Job Description Matcher",
    page_icon="📄",
    layout="wide",
)

try:
    SECRET_API_URL = st.secrets.get("API_URL", "")
except Exception:
    SECRET_API_URL = ""

API_URL = (SECRET_API_URL or os.getenv("API_URL", "")).strip().rstrip("/")

USE_REMOTE_API = False
if API_URL:
    try:
        r = requests.get(f"{API_URL}/health", timeout=3)
        if r.status_code == 200:
            USE_REMOTE_API = True
    except Exception:
        USE_REMOTE_API = False
else:
    try:
        r = requests.get("http://127.0.0.1:8000/health", timeout=1)
        if r.status_code == 200:
            API_URL = "http://127.0.0.1:8000"
            USE_REMOTE_API = True
    except Exception:
        USE_REMOTE_API = False

if not USE_REMOTE_API:
    from backend.database import init_db, SessionLocal, MatchRecord
    from backend.nlp_engine import analyze_resume_jd, extract_text_from_pdf
    init_db()


# --- Unified Data Access Layer ---

def run_match_request(candidate_name: str, job_title: str, resume_text: str, jd_text: str, engine_mode: str, uploaded_file=None) -> dict:
    if USE_REMOTE_API:
        if uploaded_file is not None:
            files = {"resume_file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type or "application/pdf")}
            resp = requests.post(
                f"{API_URL}/match-pdf",
                files=files,
                data={
                    "jd_text": jd_text,
                    "candidate_name": candidate_name,
                    "job_title": job_title,
                    "engine_mode": engine_mode,
                },
                timeout=60,
            )
            resp.raise_for_status()
            return resp.json()
        else:
            resp = requests.post(
                f"{API_URL}/match-text",
                json={
                    "candidate_name": candidate_name,
                    "job_title": job_title,
                    "resume_text": resume_text,
                    "jd_text": jd_text,
                    "engine_mode": engine_mode,
                },
                timeout=60,
            )
            resp.raise_for_status()
            return resp.json()

    # Direct in-process fallback (Streamlit Cloud standalone mode)
    final_resume = resume_text
    if uploaded_file is not None:
        raw = uploaded_file.getvalue()
        if uploaded_file.name.lower().endswith(".pdf"):
            final_resume = extract_text_from_pdf(raw)
        else:
            final_resume = raw.decode("utf-8", errors="ignore")

    if not final_resume.strip() or not jd_text.strip():
        raise ValueError("Both Resume and Job Description content must be provided.")

    result = analyze_resume_jd(final_resume, jd_text, engine_mode)
    db = SessionLocal()
    try:
        rec = MatchRecord(
            candidate_name=candidate_name or "Candidate",
            job_title=job_title or "Target Role",
            engine_used=engine_mode,
            overall_score=result["overall_score"],
            semantic_score=result["semantic_score"],
            tfidf_score=result["tfidf_score"],
            skill_coverage=result["skill_coverage"],
            experience_years=result["resume_entities"]["experience_years"],
            matched_skills=", ".join(result["matched_skills"]),
            missing_skills=", ".join(result["missing_skills"]),
            resume_excerpt=final_resume[:300],
            jd_excerpt=jd_text[:300],
        )
        db.add(rec)
        db.commit()
        db.refresh(rec)
        result["record_id"] = rec.id
        result["candidate_name"] = rec.candidate_name
        result["job_title"] = rec.job_title
        result["extracted_resume_text"] = final_resume
        return result
    finally:
        db.close()


def fetch_records(limit: int = 200) -> list:
    if USE_REMOTE_API:
        resp = requests.get(f"{API_URL}/records", params={"limit": limit}, timeout=15)
        resp.raise_for_status()
        return resp.json()

    db = SessionLocal()
    try:
        rows = db.query(MatchRecord).order_by(MatchRecord.id.desc()).limit(limit).all()
        return [
            {
                "id": r.id,
                "candidate_name": r.candidate_name,
                "job_title": r.job_title,
                "engine_used": r.engine_used,
                "overall_score": r.overall_score,
                "semantic_score": r.semantic_score,
                "tfidf_score": r.tfidf_score,
                "skill_coverage": r.skill_coverage,
                "experience_years": r.experience_years,
                "matched_skills": r.matched_skills,
                "missing_skills": r.missing_skills,
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ]
    finally:
        db.close()


def clear_all_records():
    if USE_REMOTE_API:
        resp = requests.delete(f"{API_URL}/records", timeout=15)
        resp.raise_for_status()
        return
    db = SessionLocal()
    try:
        db.query(MatchRecord).delete()
        db.commit()
    finally:
        db.close()


def fetch_benchmark() -> dict:
    if USE_REMOTE_API:
        resp = requests.get(f"{API_URL}/benchmark", timeout=15)
        resp.raise_for_status()
        return resp.json()
    bench_path = os.path.join(ROOT_DIR, "artifacts", "benchmark_metrics.json")
    with open(bench_path, encoding="utf-8") as f:
        return json.load(f)


# --- Sidebar Controls ---
st.sidebar.header("⚙️ Matching Engine Settings")
engine_choice = st.sidebar.selectbox(
    "Similarity & Extraction Engine",
    options=["hybrid", "tfidf_only"],
    format_func=lambda x: (
        "Hybrid (Sentence-Transformers + TF-IDF + spaCy)"
        if x == "hybrid"
        else "Fast Lexical (TF-IDF Cosine + spaCy Skills)"
    ),
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Explainable Scoring Weights:**")
st.sidebar.markdown(
    "- 🧠 **45%** Semantic Similarity (`all-MiniLM-L6-v2`)\n"
    "- 🛠️ **35%** Required Skill Coverage (`spaCy` + Taxonomy)\n"
    "- 📝 **20%** Lexical Overlap (`TF-IDF` Cosine)"
)
st.sidebar.markdown("---")
mode_label = f"FastAPI ({API_URL})" if USE_REMOTE_API else "Standalone Cloud Engine (SQLite)"
st.sidebar.caption(f"Backend Mode: `{mode_label}`")

# --- Header ---
st.title("📄 Smart Resume-to-Job Description Matcher")
st.caption("NLP-01 • HR Tech Talent Screening (spaCy NER • Skill Extraction • TF-IDF & Sentence-Transformers) • FastAPI + SQLite")

tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 Single Resume & JD Matcher",
    "📂 Batch Candidate Screening (CSV)",
    "🗄️ Recruiter Database (SQLite)",
    "📊 TF-IDF vs. Sentence-Transformers Benchmark",
])

SAMPLE_RESUME = (
    "Naga Deepak — AI/ML Engineer with 2 years of hands-on experience building NLP and Generative AI pipelines. "
    "Skilled in Python, FastAPI, Streamlit, spaCy, Hugging Face Transformers, LangChain, RAG, SQL, and Git. "
    "Developed automated text classification and document retrieval systems deployed on Azure."
)

SAMPLE_JD = (
    "Hiring an AI/ML NLP Engineer with 2+ years of experience. Must have strong skills in Python, NLP, spaCy, "
    "Sentence-Transformers, FastAPI, Docker, Kubernetes, PostgreSQL, and AWS."
)

# --- TAB 1: SINGLE RESUME & JD MATCHER ---
with tab1:
    st.subheader("Explainable Candidate-to-Role Alignment")

    meta_c1, meta_c2 = st.columns(2)
    with meta_c1:
        cand_name = st.text_input("Candidate Name", value="Naga Deepak")
    with meta_c2:
        job_title = st.text_input("Target Job Role", value="AI / NLP Engineer")

    input_mode = st.radio(
        "Resume Input Format",
        options=["Paste Resume Text", "Upload PDF / TXT Resume"],
        horizontal=True,
    )

    col_res, col_jd = st.columns(2)
    uploaded_resume = None
    resume_text_input = ""

    with col_res:
        if input_mode == "Upload PDF / TXT Resume":
            uploaded_resume = st.file_uploader("Upload Candidate Resume (.pdf or .txt)", type=["pdf", "txt"])
        else:
            resume_text_input = st.text_area("Candidate Resume Text", value=SAMPLE_RESUME, height=190)

    with col_jd:
        jd_text_input = st.text_area("Job Description (JD) Text", value=SAMPLE_JD, height=190)

    if st.button("Compute Explainable Match Score", type="primary"):
        try:
            with st.spinner("Extracting skills, NER entities, and computing similarity embeddings..."):
                res = run_match_request(
                    candidate_name=cand_name,
                    job_title=job_title,
                    resume_text=resume_text_input,
                    jd_text=jd_text_input,
                    engine_mode=engine_choice,
                    uploaded_file=uploaded_resume,
                )

            st.success(f"**Hiring Verdict:** {res['verdict']}  (Saved to SQLite Record `#{res['record_id']}`)")

            # Top KPI Score Breakdown
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Overall Match Score", f"{res['overall_score']:.1f}%")
            k2.metric("Semantic Similarity", f"{res['semantic_score']:.1f}%")
            k3.metric("Skill Coverage", f"{res['skill_coverage']:.1f}%")
            k4.metric("TF-IDF Cosine", f"{res['tfidf_score']:.1f}%")

            # Score Breakdown Bar Chart + Skill Gap Analysis
            chart_col, skill_col = st.columns([1.1, 1.3])
            with chart_col:
                st.markdown("**Score Component Breakdown**")
                breakdown_df = pd.DataFrame({
                    "Metric": ["Overall Composite", "Semantic (MiniLM)", "Skill Coverage", "TF-IDF Cosine", "Experience Match"],
                    "Score": [
                        res["overall_score"],
                        res["semantic_score"],
                        res["skill_coverage"],
                        res["tfidf_score"],
                        res["experience_alignment"],
                    ],
                })
                fig, ax = plt.subplots(figsize=(6, 3.2))
                colors = ["#1D4ED8", "#7C3AED", "#059669", "#D97706", "#0284C7"]
                bars = ax.barh(breakdown_df["Metric"][::-1], breakdown_df["Score"][::-1], color=colors[::-1])
                ax.set_xlim(0, 110)
                ax.set_xlabel("Percentage (%)")
                for bar in bars:
                    w = bar.get_width()
                    ax.text(w + 1.5, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=8.5)
                st.pyplot(fig)
                plt.close(fig)

            with skill_col:
                st.markdown("**Skill Extraction & Gap Analysis**")
                matched_str = ", ".join([f"`{s}`" for s in res["matched_skills"]]) or "_None detected_"
                missing_str = ", ".join([f"`{s}`" for s in res["missing_skills"]]) or "_None — 100% JD skills covered!_"
                extra_str = ", ".join([f"`{s}`" for s in res["extra_skills"]]) or "_None_"

                st.markdown(f"✅ **Matched Skills ({len(res['matched_skills'])}):** {matched_str}")
                st.markdown(f"❌ **Missing JD Skills ({len(res['missing_skills'])}):** {missing_str}")
                st.markdown(f"➕ **Additional Candidate Skills ({len(res['extra_skills'])}):** {extra_str}")

                st.markdown("---")
                ent = res["resume_entities"]
                st.markdown(
                    f"**Extracted Experience:** `{ent['experience_years']} yrs` (JD Requires: `{res['jd_entities']['experience_years']} yrs`)  \n"
                    f"**Education Keywords:** `{', '.join(ent['education']) or 'Not specified'}`"
                )

        except Exception as e:
            st.error(f"Matching error: {e}")

# --- TAB 2: BATCH CANDIDATE SCREENING ---
with tab2:
    st.subheader("Rank Multiple Candidates Against One Job Description")
    st.info("Upload a CSV containing `candidate_name` and `resume_text` columns to rank an entire applicant pool automatically.")

    sample_pool = pd.DataFrame({
        "candidate_name": ["Aarav Sharma", "Priya Nair", "Rohan Verma"],
        "resume_text": [
            "Senior NLP Engineer with 4 years experience in Python, spaCy, Sentence-Transformers, FastAPI, Docker, AWS, and PostgreSQL.",
            "Frontend Developer with 2 years experience in React, TypeScript, HTML, CSS, JavaScript, and Node.js.",
            "Data Scientist with 3 years experience in Python, Pandas, Scikit-Learn, SQL, Docker, and machine learning pipelines.",
        ],
    })
    st.download_button(
        "⬇️ Download Sample Candidate Pool CSV",
        data=sample_pool.to_csv(index=False).encode("utf-8"),
        file_name="sample_candidates.csv",
        mime="text/csv",
    )

    batch_jd = st.text_area("Target Job Description for Batch Ranking", value=SAMPLE_JD, height=110)
    batch_csv = st.file_uploader("Upload Candidates CSV", type=["csv"])

    if batch_csv and st.button("Screen & Rank All Candidates", type="primary"):
        try:
            df_pool = pd.read_csv(io.BytesIO(batch_csv.getvalue()))
            res_col = next((c for c in df_pool.columns if c.lower() in ["resume_text", "resume", "text", "cv"]), None)
            name_col = next((c for c in df_pool.columns if c.lower() in ["candidate_name", "name", "candidate"]), None)
            if not res_col:
                st.error("CSV must contain a `resume_text` (or `resume`) column.")
            else:
                ranked = []
                with st.spinner("Ranking candidates..."):
                    for idx, row in df_pool.iterrows():
                        cname = str(row[name_col]) if name_col else f"Candidate-{idx+1}"
                        rtext = str(row[res_col])
                        out = run_match_request(cname, "Batch Role", rtext, batch_jd, engine_choice)
                        ranked.append({
                            "Candidate": cname,
                            "Overall Score (%)": out["overall_score"],
                            "Semantic (%)": out["semantic_score"],
                            "Skill Coverage (%)": out["skill_coverage"],
                            "Matched Skills": ", ".join(out["matched_skills"]),
                            "Missing Skills": ", ".join(out["missing_skills"]),
                            "Verdict": out["verdict"],
                        })

                ranked_df = pd.DataFrame(ranked).sort_values("Overall Score (%)", ascending=False)
                st.success(f"Ranked **{len(ranked_df)}** candidates and logged all evaluations to SQLite!")
                st.dataframe(ranked_df, use_container_width=True)
                st.download_button(
                    "⬇️ Download Ranked Shortlist CSV",
                    data=ranked_df.to_csv(index=False).encode("utf-8"),
                    file_name="ranked_candidate_shortlist.csv",
                    mime="text/csv",
                )
        except Exception as e:
            st.error(f"Batch screening error: {e}")

# --- TAB 3: RECRUITER SQLITE DATABASE ---
with tab3:
    st.subheader("Stored Candidate Evaluations (SQLite)")
    c1, c2 = st.columns([4, 1])
    with c2:
        if st.button("🗑️ Clear History"):
            clear_all_records()
            st.rerun()

    try:
        records = fetch_records(limit=200)
        if not records:
            st.info("No candidate screenings logged yet. Run a match in Tab 1 or Tab 2 to populate SQLite.")
        else:
            df_rec = pd.DataFrame(records)
            m1, m2, m3 = st.columns(3)
            m1.metric("Total Candidates Screened", len(df_rec))
            m2.metric("Average Match Score", f"{df_rec['overall_score'].mean():.1f}%")
            top_row = df_rec.loc[df_rec["overall_score"].idxmax()]
            m3.metric("Top Candidate", f"{top_row['candidate_name']} ({top_row['overall_score']:.1f}%)")

            st.bar_chart(df_rec.set_index("candidate_name")["overall_score"])
            st.dataframe(df_rec, use_container_width=True)
    except Exception as e:
        st.error(f"Database read error: {e}")

# --- TAB 4: BENCHMARK & EVALUATION ---
with tab4:
    st.subheader("Model Benchmark: TF-IDF Cosine vs. Sentence-Transformers (all-MiniLM-L6-v2)")
    try:
        bench = fetch_benchmark()
        comp_df = pd.DataFrame([
            {
                "Similarity Architecture": "TF-IDF Vectorizer + Cosine Similarity (Lexical Baseline)",
                "Pairwise Classification Accuracy": f"{bench['tfidf']['accuracy']*100:.2f}%",
                "Macro F1-Score": f"{bench['tfidf']['macro_f1']*100:.2f}%",
                "Pearson Score Correlation": f"{bench['tfidf']['pearson_r']:.3f}",
            },
            {
                "Similarity Architecture": "Sentence-Transformers all-MiniLM-L6-v2 + Skill Coverage (Hybrid)",
                "Pairwise Classification Accuracy": f"{bench['sentence_transformer']['accuracy']*100:.2f}%",
                "Macro F1-Score": f"{bench['sentence_transformer']['macro_f1']*100:.2f}%",
                "Pearson Score Correlation": f"{bench['sentence_transformer']['pearson_r']:.3f}",
            },
        ])
        st.table(comp_df)

        col_a, col_b = st.columns(2)
        labels = ["Low Fit", "Moderate Fit", "Strong Fit"]
        with col_a:
            st.markdown("**TF-IDF Cosine Baseline — Fit Tier Confusion Matrix**")
            fig1, ax1 = plt.subplots(figsize=(5, 3.8))
            sns.heatmap(bench["tfidf"]["confusion_matrix"], annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax1)
            ax1.set_xlabel("Predicted Fit")
            ax1.set_ylabel("Ground Truth Fit")
            st.pyplot(fig1)
            plt.close(fig1)

        with col_b:
            st.markdown("**Sentence-Transformers Hybrid — Fit Tier Confusion Matrix**")
            fig2, ax2 = plt.subplots(figsize=(5, 3.8))
            sns.heatmap(bench["sentence_transformer"]["confusion_matrix"], annot=True, fmt="d", cmap="Purples", xticklabels=labels, yticklabels=labels, ax=ax2)
            ax2.set_xlabel("Predicted Fit")
            ax2.set_ylabel("Ground Truth Fit")
            st.pyplot(fig2)
            plt.close(fig2)
    except Exception as e:
        st.error(f"Could not load benchmark metrics: {e}")
