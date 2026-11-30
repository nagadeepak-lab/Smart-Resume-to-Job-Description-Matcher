from io import BytesIO
from pathlib import Path
import unittest

from pypdf import PdfWriter

from modules.experience_extractor import (
    extract_experience_years,
    extract_resume_details,
)
from modules.recommendations import generate_recommendations
from modules.resume_parser import (
    ResumeParsingError,
    _sanitize_unicode,
    extract_resume_text,
)
from modules.similarity import combine_scores, tfidf_similarity
from modules.skill_extractor import extract_skills, load_skill_catalog


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ResumeParserTests(unittest.TestCase):
    def test_extracts_utf8_text(self):
        text = extract_resume_text("resume.txt", "Jordan Taylor".encode("utf-8"))
        self.assertEqual(text, "Jordan Taylor")

    def test_rejects_empty_file(self):
        with self.assertRaisesRegex(ResumeParsingError, "empty"):
            extract_resume_text("resume.txt", b"")

    def test_rejects_punctuation_only_text(self):
        with self.assertRaisesRegex(ResumeParsingError, "readable resume text"):
            extract_resume_text("resume.txt", b"---")

    def test_repairs_invalid_surrogates_without_losing_valid_unicode(self):
        malformed = "Name \ud83c"
        valid_surrogate_pair = "flag \ud83c\uddf7"
        self.assertEqual(_sanitize_unicode(malformed), "Name \ufffd")
        self.assertEqual(_sanitize_unicode(valid_surrogate_pair), "flag \U0001f1f7")

    def test_rejects_pdf_without_extractable_text(self):
        pdf = BytesIO()
        writer = PdfWriter()
        writer.add_blank_page(width=72, height=72)
        writer.write(pdf)
        with self.assertRaisesRegex(ResumeParsingError, "No selectable text"):
            extract_resume_text("resume.pdf", pdf.getvalue())


class SkillExtractionTests(unittest.TestCase):
    def test_loads_editable_catalog_and_matches_whole_skills(self):
        catalog = load_skill_catalog(PROJECT_ROOT / "data" / "skills.csv")
        found = extract_skills(
            "Python, Node.js, and problem solving. Pythonista is not Python.",
            catalog,
        )
        self.assertEqual(found, ["Node.js", "Problem Solving", "Python"])


class ExperienceExtractionTests(unittest.TestCase):
    def test_detects_explicit_experience_and_contact_details(self):
        resume = (
            "Jordan Taylor\n"
            "jordan@example.com | +1 (202) 555-0147\n"
            "AI/ML Engineer with 2 years of experience.\n"
            "Work Experience\n"
            "AI/ML Engineer | Northstar Analytics\n"
            "Education\n"
            "B.Tech in Computer Science"
        )
        details = extract_resume_details(resume)
        self.assertEqual(details["candidate_name"], "Jordan Taylor")
        self.assertEqual(details["email"], "jordan@example.com")
        self.assertIsNotNone(details["phone"])
        self.assertEqual(details["experience_years"], 2.0)
        self.assertIn("AI/ML Engineer", details["job_titles"])
        self.assertIn("Northstar Analytics", details["work_experience"])
        self.assertIn("Northstar Analytics", details["organizations"])
        self.assertNotIn("Python", details["organizations"])
        self.assertNotIn("SQL", details["organizations"])
        self.assertNotIn("Professional Summary", details["organizations"])
        self.assertNotIn("Computer Science", details["organizations"])

    def test_reports_undetected_experience_as_none(self):
        self.assertIsNone(extract_experience_years("Python developer, team projects."))

    def test_does_not_report_a_skill_heading_as_candidate_name(self):
        details = extract_resume_details(
            "Machine Learning\n3 years of experience"
        )
        self.assertIsNone(details["candidate_name"])


class SimilarityTests(unittest.TestCase):
    def test_tfidf_similarity_is_deterministic(self):
        text = "Python developer building NLP services"
        self.assertEqual(tfidf_similarity(text, text), 100.0)
        self.assertEqual(
            tfidf_similarity("accounting and payroll", "Python NLP engineering"),
            0.0,
        )

    def test_weighted_score_uses_normalized_configurable_weights(self):
        score = combine_scores(
            semantic_score=80,
            skill_score=60,
            tfidf_score=100,
            weights={"semantic": 50, "skills": 30, "tfidf": 20},
        )
        self.assertEqual(score, 78.0)

    def test_weighted_score_requires_nonzero_weight(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            combine_scores(80, 60, 100, {"semantic": 0, "skills": 0, "tfidf": 0})


class RecommendationTests(unittest.TestCase):
    def test_suggestions_reference_missing_skills_and_resume_gaps(self):
        recommendations = generate_recommendations(
            resume_text="Engineer with Python experience.",
            jd_text="Build projects with Python and AWS.",
            missing_skills=["AWS"],
            resume_details={"experience_years": None, "job_titles": []},
        )
        combined = " ".join(recommendations)
        self.assertIn("AWS", combined)
        self.assertIn("professional summary", combined)
        self.assertIn("measurable outcomes", combined)
        self.assertIn("project", combined)
        self.assertIn("role dates", combined)

    def test_detected_quantified_achievement_does_not_get_flagged(self):
        recommendations = generate_recommendations(
            resume_text=(
                "Professional Summary\n"
                "AI/ML Engineer with 2 years of experience.\n"
                "- Reduced document review time by 30%."
            ),
            jd_text="AI/ML Engineer with Python.",
            missing_skills=[],
            resume_details={
                "experience_years": 2.0,
                "job_titles": ["AI/ML Engineer"],
            },
        )
        self.assertFalse(
            any("measurable outcomes" in item for item in recommendations)
        )


if __name__ == "__main__":
    unittest.main()
