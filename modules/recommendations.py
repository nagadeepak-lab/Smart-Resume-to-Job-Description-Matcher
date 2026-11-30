import re
from collections.abc import Mapping, Sequence


_MEASURABLE_RESULT_PATTERN = re.compile(
    r"\b(?:increased|improved|reduced|saved|grew|generated|delivered|"
    r"achieved|automated|cut|raised)\b.{0,100}\b\d+(?:\.\d+)?\s*"
    r"(?:%|\bpercent\b|\busers?\b|\bcustomers?\b|\bhours?\b|\bdays?\b|"
    r"\bweeks?\b|\bmonths?\b|\bprojects?\b|\bteams?\b|\bdollars?\b|"
    r"\brevenue\b|\brecords?\b)",
    flags=re.IGNORECASE,
)
_SUMMARY_PATTERN = re.compile(
    r"(?im)^\s*(?:professional\s+)?(?:summary|profile|objective)\s*:?\s*$"
)


def generate_recommendations(
    resume_text: str,
    jd_text: str,
    missing_skills: Sequence[str],
    resume_details: Mapping[str, object] | None = None,
) -> list[str]:
    """Generate evidence-based resume suggestions from the two supplied texts."""
    details = resume_details or {}
    resume_lower = resume_text.casefold()
    jd_lower = jd_text.casefold()
    recommendations: list[str] = []

    if missing_skills:
        skill_list = ", ".join(missing_skills)
        recommendations.append(
            "If you genuinely have experience with "
            f"{skill_list}, add those skills with a specific example; do not add "
            "skills you cannot support."
        )

    if not _SUMMARY_PATTERN.search(resume_text):
        recommendations.append(
            "Add a short professional summary that connects your experience to "
            "the role's requirements."
        )

    if not _MEASURABLE_RESULT_PATTERN.search(resume_text):
        recommendations.append(
            "Add measurable outcomes to relevant achievements, such as time saved, "
            "accuracy improved, or users supported."
        )

    if "project" in jd_lower and not re.search(r"\bprojects?\b", resume_lower):
        recommendations.append(
            "The job description emphasizes projects; add a relevant project with "
            "your contribution, tools, and outcome."
        )

    if details.get("experience_years") is None:
        recommendations.append(
            "Make work history easier to assess by listing role dates, "
            "responsibilities, and total experience where applicable."
        )

    if not details.get("job_titles"):
        recommendations.append(
            "Use clear job titles for each position so relevant experience is easy "
            "to identify."
        )

    if not recommendations:
        recommendations.append(
            "No high-priority changes were detected from these inputs; keep "
            "tailoring the resume to each role and verify every claim."
        )

    return recommendations
