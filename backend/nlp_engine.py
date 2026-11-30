import re
import io
import gc
import spacy
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Curated cross-domain technical & soft skill taxonomy for deterministic + NER extraction
SKILL_TAXONOMY = {
    "python", "java", "c++", "c#", "javascript", "typescript", "sql", "nosql", "r", "go", "rust",
    "html", "css", "react", "angular", "vue", "node.js", "express", "django", "flask", "fastapi",
    "spring boot", "rest api", "graphql", "microservices",
    "machine learning", "deep learning", "nlp", "natural language processing", "computer vision",
    "spacy", "nltk", "transformers", "hugging face", "bert", "distilbert", "sentence-transformers",
    "langchain", "langgraph", "rag", "llm", "generative ai", "prompt engineering",
    "tensorflow", "pytorch", "keras", "scikit-learn", "xgboost", "lightgbm",
    "pandas", "numpy", "scipy", "matplotlib", "seaborn", "plotly", "tableau", "power bi",
    "aws", "azure", "gcp", "docker", "kubernetes", "ci/cd", "git", "github", "linux",
    "postgresql", "mysql", "mongodb", "sqlite", "redis", "elasticsearch", "spark", "hadoop", "airflow",
    "data structures", "algorithms", "oop", "system design", "agile", "scrum", "unit testing", "pytest"
}

_nlp = None
_st_model = None


def get_spacy_nlp():
    global _nlp
    if _nlp is None:
        try:
            _nlp = spacy.load("en_core_web_sm")
        except OSError:
            # Blank English tokenizer/sentencizer fallback if en_core_web_sm is not downloaded yet
            _nlp = spacy.blank("en")
            if "sentencizer" not in _nlp.pipe_names:
                _nlp.add_pipe("sentencizer")
    return _nlp


def get_sentence_transformer():
    global _st_model
    if _st_model is None:
        from sentence_transformers import SentenceTransformer
        _st_model = SentenceTransformer("all-MiniLM-L6-v2")
        gc.collect()
    return _st_model


def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages = []
    for page in reader.pages:
        txt = page.extract_text() or ""
        pages.append(txt)
    return "\n".join(pages).strip()


def clean_text(text: str) -> str:
    text = str(text).strip()
    text = re.sub(r"\s+", " ", text)
    return text


def extract_entities_and_experience(text: str) -> dict:
    nlp = get_spacy_nlp()
    doc = nlp(text[:15000])

    orgs = []
    dates = []
    if "ner" in nlp.pipe_names:
        orgs = sorted(list({ent.text.strip() for ent in doc.ents if ent.label_ == "ORG" and len(ent.text.strip()) > 1}))[:10]
        dates = sorted(list({ent.text.strip() for ent in doc.ents if ent.label_ == "DATE"}))[:10]

    # Extract years of experience via regex patterns (e.g., "3+ years", "2.5 yrs")
    exp_matches = re.findall(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:experience|exp)?", text.lower())
    years = max([float(m) for m in exp_matches], default=0.0)

    # Extract education keywords
    edu_patterns = ["b.tech", "b.e", "b.sc", "m.tech", "m.sc", "mba", "ph.d", "bachelor", "master", "computer science", "engineering"]
    found_edu = [e.upper() if len(e) <= 6 else e.title() for e in edu_patterns if re.search(rf"\b{re.escape(e)}\b", text.lower())]

    return {
        "organizations": orgs,
        "dates": dates,
        "experience_years": years,
        "education": list(dict.fromkeys(found_edu)),
    }


def extract_skills(text: str) -> list:
    lowered = text.lower()
    found = set()
    for skill in SKILL_TAXONOMY:
        pattern = rf"(?<![a-z0-9]){re.escape(skill)}(?![a-z0-9])"
        if re.search(pattern, lowered):
            found.add(skill)

    # Also capture uppercase acronyms (2-6 chars) like AWS, NLP, SQL, API, ETL, CI/CD
    acronyms = re.findall(r"\b[A-Z]{2,6}(?:/[A-Z]{2,4})?\b", text)
    stop_acronyms = {"THE", "AND", "FOR", "WITH", "FROM", "THIS", "THAT", "PDF", "GPA", "CGPA", "USA", "INDIA"}
    for acr in acronyms:
        if acr not in stop_acronyms and acr.lower() in SKILL_TAXONOMY:
            found.add(acr.lower())

    return sorted(found)


def compute_tfidf_similarity(resume_text: str, jd_text: str) -> float:
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=3000)
    try:
        mat = vectorizer.fit_transform([resume_text, jd_text])
        sim = float(cosine_similarity(mat[0:1], mat[1:2])[0][0])
    except ValueError:
        sim = 0.0
    return round(max(0.0, min(1.0, sim)) * 100.0, 2)


def compute_semantic_similarity(resume_text: str, jd_text: str) -> float:
    model = get_sentence_transformer()
    embeddings = model.encode([resume_text[:4000], jd_text[:4000]], normalize_embeddings=True)
    sim = float(embeddings[0] @ embeddings[1])
    return round(max(0.0, min(1.0, sim)) * 100.0, 2)


def analyze_resume_jd(
    resume_text: str,
    jd_text: str,
    engine_mode: str = "hybrid",
) -> dict:
    res_clean = clean_text(resume_text)
    jd_clean = clean_text(jd_text)

    res_skills = extract_skills(res_clean)
    jd_skills = extract_skills(jd_clean)

    matched_skills = sorted(list(set(res_skills).intersection(set(jd_skills))))
    missing_skills = sorted(list(set(jd_skills) - set(res_skills)))
    extra_skills = sorted(list(set(res_skills) - set(jd_skills)))

    if jd_skills:
        skill_coverage = round((len(matched_skills) / len(jd_skills)) * 100.0, 2)
    else:
        skill_coverage = 100.0 if res_skills else 0.0

    tfidf_score = compute_tfidf_similarity(res_clean, jd_clean)

    if engine_mode == "tfidf_only":
        semantic_score = tfidf_score
        overall_score = round(0.45 * tfidf_score + 0.55 * skill_coverage, 2)
    else:
        semantic_score = compute_semantic_similarity(res_clean, jd_clean)
        # Explainable weighted composite score:
        # 45% Sentence-Transformer Semantic Similarity + 35% Required Skill Coverage + 20% TF-IDF Lexical Overlap
        overall_score = round(
            0.45 * semantic_score + 0.35 * skill_coverage + 0.20 * tfidf_score,
            2,
        )

    res_entities = extract_entities_and_experience(res_clean)
    jd_entities = extract_entities_and_experience(jd_clean)

    # Experience alignment bonus/note
    req_years = jd_entities["experience_years"]
    cand_years = res_entities["experience_years"]
    if req_years > 0:
        exp_ratio = min(cand_years / req_years, 1.0) * 100.0
    else:
        exp_ratio = 100.0

    if overall_score >= 78:
        verdict = "Strong Match — Shortlist Immediately"
    elif overall_score >= 58:
        verdict = "Moderate Match — Review Missing Skills"
    else:
        verdict = "Low Match — Significant Skill / Domain Gap"

    return {
        "overall_score": overall_score,
        "semantic_score": semantic_score,
        "tfidf_score": tfidf_score,
        "skill_coverage": skill_coverage,
        "experience_alignment": round(exp_ratio, 2),
        "verdict": verdict,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "extra_skills": extra_skills,
        "resume_skills": res_skills,
        "jd_skills": jd_skills,
        "resume_entities": res_entities,
        "jd_entities": jd_entities,
        "engine_used": engine_mode,
    }
