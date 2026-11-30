from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from modules.experience_extractor import (
    extract_experience_years,
    extract_resume_details,
    extract_job_titles,
    spacy_ner_available,
)
from modules.recommendations import generate_recommendations
from modules.resume_parser import ResumeParsingError, extract_resume_text
from modules.similarity import (
    DEFAULT_WEIGHTS,
    combine_scores,
    normalize_weights,
    semantic_similarity,
    tfidf_similarity,
)
from modules.skill_extractor import extract_skills, load_skill_catalog


PROJECT_ROOT = Path(__file__).resolve().parent
ANALYSIS_RESULT_SCHEMA_VERSION = 1

st.set_page_config(
    page_title="Smart Resume Matcher",
    page_icon="📄",
    layout="wide",
)

stylesheet = (PROJECT_ROOT / "assets" / "style.css").read_text(encoding="utf-8")
st.markdown(f"<style>{stylesheet}</style>", unsafe_allow_html=True)

st.title("Smart Resume-to-Job Description Matcher")
st.caption(
    "Compare a resume with a job description using explainable NLP signals. "
    "This is an informational match estimate, not an official ATS score."
)

with st.sidebar:
    st.subheader("Scoring weights")
    semantic_weight = st.slider(
        "Semantic similarity",
        min_value=0,
        max_value=100,
        value=int(DEFAULT_WEIGHTS["semantic"]),
        step=5,
    )
    skills_weight = st.slider(
        "Required skill coverage",
        min_value=0,
        max_value=100,
        value=int(DEFAULT_WEIGHTS["skills"]),
        step=5,
    )
    tfidf_weight = st.slider(
        "TF-IDF similarity",
        min_value=0,
        max_value=100,
        value=int(DEFAULT_WEIGHTS["tfidf"]),
        step=5,
    )
    selected_weights = {
        "semantic": float(semantic_weight),
        "skills": float(skills_weight),
        "tfidf": float(tfidf_weight),
    }
    if sum(selected_weights.values()) > 0:
        effective_weights = normalize_weights(selected_weights)
        st.caption(
            "Effective weights (normalized): "
            f"Semantic {effective_weights['semantic']:.0%} · "
            f"Skills {effective_weights['skills']:.0%} · "
            f"TF-IDF {effective_weights['tfidf']:.0%}"
        )
    else:
        st.warning("Set at least one weight above zero before analyzing.")
    st.divider()
    st.caption(
        "Resume text is analyzed in this app session and is not saved to a "
        "database by this Streamlit interface."
    )

if not spacy_ner_available():
    st.info(
        "The spaCy English NER model is not installed. Rule-based extraction will "
        "still run; install `en_core_web_sm` to enable named-entity extraction."
    )

with st.expander("Try the included sample files"):
    st.info(
        "Upload the sample resume in the resume field. Paste the sample job "
        "description into the job description field; do not upload the JD file "
        "as the resume."
    )
    sample_resume = (PROJECT_ROOT / "data" / "sample_resume.txt").read_bytes()
    sample_jd = (PROJECT_ROOT / "data" / "sample_job_description.txt").read_bytes()
    sample_col, jd_col = st.columns(2)
    sample_col.download_button(
        "Download sample resume",
        data=sample_resume,
        file_name="sample_resume.txt",
        mime="text/plain",
    )
    jd_col.download_button(
        "Download sample job description",
        data=sample_jd,
        file_name="sample_job_description.txt",
        mime="text/plain",
    )

with st.form("resume_match_form"):
    resume_file = st.file_uploader(
        "Upload a resume",
        type=["pdf", "txt"],
        help="Text-based PDFs and UTF-8 TXT files are supported.",
    )
    jd_text = st.text_area(
        "Job description",
        height=220,
        placeholder="Paste the complete job description here...",
    )
    submitted = st.form_submit_button(
        "Analyze resume",
        type="primary",
    )

if submitted:
    st.session_state.pop("analysis_result", None)
    if resume_file is None:
        st.error("Upload a PDF or TXT resume before analyzing.")
    elif not jd_text.strip():
        st.error("Paste a job description before analyzing.")
    elif not any(character.isalnum() for character in jd_text):
        st.error("Enter a job description containing readable words or numbers.")
    elif sum(selected_weights.values()) <= 0:
        st.error("Set at least one scoring weight above zero.")
    else:
        try:
            resume_text = extract_resume_text(
                resume_file.name,
                resume_file.getvalue(),
            )
            if not resume_text.strip():
                raise ResumeParsingError("The resume contains no readable text.")

            with st.spinner(
                "Analyzing resume and job description. The sentence model may "
                "download on its first use..."
            ):
                skill_catalog = load_skill_catalog()
                resume_skills = extract_skills(resume_text, skill_catalog)
                jd_skills = extract_skills(jd_text, skill_catalog)
                matched_skills = sorted(
                    set(resume_skills).intersection(jd_skills),
                    key=str.casefold,
                )
                missing_skills = sorted(
                    set(jd_skills).difference(resume_skills),
                    key=str.casefold,
                )
                skill_score = (
                    len(matched_skills) / len(jd_skills) * 100.0
                    if jd_skills
                    else 0.0
                )
                details = extract_resume_details(resume_text, skill_catalog)
                semantic_score = semantic_similarity(resume_text, jd_text)
                lexical_score = tfidf_similarity(resume_text, jd_text)
                final_score = combine_scores(
                    semantic_score,
                    skill_score,
                    lexical_score,
                    selected_weights,
                )

            st.session_state["analysis_result"] = {
                "schema_version": ANALYSIS_RESULT_SCHEMA_VERSION,
                "resume_text": resume_text,
                "jd_text": jd_text,
                "resume_skills": resume_skills,
                "jd_skills": jd_skills,
                "matched_skills": matched_skills,
                "missing_skills": missing_skills,
                "skill_score": round(skill_score, 2),
                "semantic_score": semantic_score,
                "tfidf_score": lexical_score,
                "score": final_score,
                "details": details,
                "required_experience": extract_experience_years(jd_text),
                "job_titles": extract_job_titles(jd_text),
            }
        except (ResumeParsingError, FileNotFoundError, ValueError) as error:
            st.error(str(error))
        except Exception as error:
            st.error(f"Analysis failed ({type(error).__name__}): {error}")

result = st.session_state.get("analysis_result")
if result and result.get("schema_version") != ANALYSIS_RESULT_SCHEMA_VERSION:
    st.session_state.pop("analysis_result", None)
    result = None
    st.info("Your previous analysis is out of date. Submit the resume again to refresh it.")

if result and sum(selected_weights.values()) > 0:
    normalized_weights = normalize_weights(selected_weights)
    current_score = combine_scores(
        result["semantic_score"],
        result["skill_score"],
        result["tfidf_score"],
        selected_weights,
    )

    st.divider()
    st.header("Analysis results")
    score_column, details_column = st.columns([1, 2])
    with score_column:
        with st.container(border=True):
            st.metric("Explainable match score", f"{current_score:.1f}%")
            st.progress(current_score / 100.0)
            st.caption(
                "An informational comparison only; not an official ATS score "
                "or a hiring decision."
            )
    with details_column:
        component_rows = [
            {
                "Component": "Semantic similarity",
                "Raw score (%)": result["semantic_score"],
                "Weight (%)": normalized_weights["semantic"] * 100,
                "Contribution (points)": (
                    result["semantic_score"] * normalized_weights["semantic"]
                ),
            },
            {
                "Component": "Required skill coverage",
                "Raw score (%)": result["skill_score"],
                "Weight (%)": normalized_weights["skills"] * 100,
                "Contribution (points)": (
                    result["skill_score"] * normalized_weights["skills"]
                ),
            },
            {
                "Component": "TF-IDF similarity",
                "Raw score (%)": result["tfidf_score"],
                "Weight (%)": normalized_weights["tfidf"] * 100,
                "Contribution (points)": (
                    result["tfidf_score"] * normalized_weights["tfidf"]
                ),
            },
        ]
        component_frame = pd.DataFrame(component_rows)
        st.subheader("How the score is calculated")
        st.dataframe(component_frame, hide_index=True)
        chart, axis = plt.subplots(figsize=(7, 3.8))
        bars = axis.barh(
            component_frame["Component"][::-1],
            component_frame["Raw score (%)"][::-1],
            color=["#f59e0b", "#10b981", "#2563eb"],
        )
        axis.set_xlim(0, 110)
        axis.set_xlabel("Component score (%)")
        axis.grid(axis="x", alpha=0.2)
        axis.set_axisbelow(True)
        for bar in bars:
            axis.text(
                bar.get_width() + 1,
                bar.get_y() + bar.get_height() / 2,
                f"{bar.get_width():.1f}%",
                va="center",
            )
        details_column.pyplot(
            chart,
            clear_figure=True,
            alt="Semantic, skill coverage, and TF-IDF component scores",
        )
        plt.close(chart)

    st.subheader("Skills comparison")
    skill_columns = st.columns(3)
    with skill_columns[0]:
        st.markdown("**Skills found in resume**")
        if result["resume_skills"]:
            st.write(", ".join(result["resume_skills"]))
        else:
            st.info("No catalog skills detected in the resume.")
    with skill_columns[1]:
        st.markdown("**Matched skills**")
        if result["matched_skills"]:
            st.success(", ".join(result["matched_skills"]))
        else:
            st.info("No matching catalog skills detected.")
    with skill_columns[2]:
        st.markdown("**Missing job skills**")
        if result["missing_skills"]:
            st.warning(", ".join(result["missing_skills"]))
        elif result["jd_skills"]:
            st.success("All detected job skills appear in the resume.")
        else:
            st.info(
                "No catalog skills were detected in the job description; skill "
                "coverage is scored as 0 rather than assumed."
            )
    st.caption(
        f"Skill coverage: {result['skill_score']:.1f}% "
        f"({len(result['matched_skills'])} of {len(result['jd_skills'])} "
        "detected job skills)."
    )

    st.subheader("Resume details")
    details = result["details"]
    profile_columns = st.columns(4)
    profile_columns[0].metric(
        "Candidate name",
        details["candidate_name"] or "Not detected",
    )
    profile_columns[1].metric("Email", details["email"] or "Not detected")
    profile_columns[2].metric("Phone", details["phone"] or "Not detected")
    candidate_years = details["experience_years"]
    required_years = result["required_experience"]
    profile_columns[3].metric(
        "Experience",
        f"{candidate_years:g} years" if candidate_years is not None else "Not detected",
    )
    if required_years is None:
        st.write("**Experience requirement:** Not detected in the job description.")
    elif candidate_years is None:
        st.write(
            f"**Experience comparison:** Job requires {required_years:g} years; "
            "candidate experience not detected."
        )
    else:
        difference = candidate_years - required_years
        difference_years = abs(difference)
        year_label = "year" if difference_years == 1 else "years"
        comparison = (
            f"{difference_years:g} {year_label} above the stated requirement"
            if difference >= 0
            else f"{difference_years:g} {year_label} below the stated requirement"
        )
        st.write(
            f"**Experience comparison:** {candidate_years:g} years detected; "
            f"job requires {required_years:g} years ({comparison})."
        )
    st.write(
        "**Education detected:** "
        + (", ".join(details["education"]) if details["education"] else "Not detected")
    )
    st.write(
        "**Resume job titles:** "
        + (", ".join(details["job_titles"]) if details["job_titles"] else "Not detected")
    )
    st.write(
        "**Job description role titles:** "
        + (", ".join(result["job_titles"]) if result["job_titles"] else "Not detected")
    )
    if details["organizations"]:
        st.write("**Organizations detected:** " + ", ".join(details["organizations"]))
    work_experience = details.get("work_experience")
    if work_experience:
        with st.expander("View detected work experience"):
            st.text(work_experience)
    else:
        st.caption("Work experience section: Not detected.")

    st.subheader("Resume improvement suggestions")
    recommendations = generate_recommendations(
        result["resume_text"],
        result["jd_text"],
        result["missing_skills"],
        details,
    )
    for recommendation in recommendations:
        st.markdown(f"- {recommendation}")

    with st.expander("View the analyzed job description"):
        st.text(result["jd_text"])
    with st.expander("View extracted resume text"):
        st.text(result["resume_text"])
elif result:
    st.info("Set at least one scoring weight above zero to display the results.")
