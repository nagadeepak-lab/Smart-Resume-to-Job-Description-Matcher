from functools import lru_cache
import math
from typing import Mapping

from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_WEIGHTS = {"semantic": 50.0, "skills": 30.0, "tfidf": 20.0}


@lru_cache(maxsize=1)
def _load_sentence_transformer() -> SentenceTransformer:
    return SentenceTransformer(MODEL_NAME)


def tfidf_similarity(resume_text: str, jd_text: str) -> float:
    """Calculate lexical similarity with TF-IDF and cosine similarity."""
    if not resume_text.strip() or not jd_text.strip():
        return 0.0

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    try:
        vectors = vectorizer.fit_transform([resume_text, jd_text])
    except ValueError:
        return 0.0

    score = float(cosine_similarity(vectors[0:1], vectors[1:2])[0, 0])
    return round(max(0.0, min(1.0, score)) * 100.0, 2)


def semantic_similarity(resume_text: str, jd_text: str) -> float:
    """Calculate semantic similarity with the local MiniLM sentence model."""
    if not resume_text.strip() or not jd_text.strip():
        return 0.0

    model = _load_sentence_transformer()
    embeddings = model.encode(
        [resume_text, jd_text],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    score = float(cosine_similarity(embeddings[0:1], embeddings[1:2])[0, 0])
    return round(max(0.0, min(1.0, score)) * 100.0, 2)


def normalize_weights(weights: Mapping[str, float]) -> dict[str, float]:
    """Validate and normalize component weights to fractions that sum to one."""
    expected = ("semantic", "skills", "tfidf")
    values = {key: float(weights.get(key, 0.0)) for key in expected}
    if any(not math.isfinite(value) or value < 0 for value in values.values()):
        raise ValueError("Scoring weights must be finite, non-negative numbers.")

    total = sum(values.values())
    if total <= 0:
        raise ValueError("Set at least one scoring weight above zero.")
    return {key: value / total for key, value in values.items()}


def combine_scores(
    semantic_score: float,
    skill_score: float,
    tfidf_score: float,
    weights: Mapping[str, float] | None = None,
) -> float:
    """Combine component percentages using validated, normalized weights."""
    components = {
        "semantic": float(semantic_score),
        "skills": float(skill_score),
        "tfidf": float(tfidf_score),
    }
    if any(
        not math.isfinite(score) or score < 0 or score > 100
        for score in components.values()
    ):
        raise ValueError("Similarity component scores must be between 0 and 100.")

    normalized = normalize_weights(weights or DEFAULT_WEIGHTS)
    return round(sum(components[key] * normalized[key] for key in components), 2)
