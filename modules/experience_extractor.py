from functools import lru_cache
import re

import spacy

from modules.skill_extractor import load_skill_catalog


_EXPERIENCE_PATTERN = re.compile(
    r"\b(?P<years>\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b"
    r"(?:[^\n.;:]{0,50}?)\bexperience\b",
    flags=re.IGNORECASE,
)
_REVERSED_EXPERIENCE_PATTERN = re.compile(
    r"\bexperience\s*(?:of|:|=|-)?\s*"
    r"(?P<years>\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b",
    flags=re.IGNORECASE,
)
_EMAIL_PATTERN = re.compile(
    r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
    flags=re.IGNORECASE,
)
_PHONE_PATTERN = re.compile(r"(?<!\w)\+?\d[\d\s().-]{7,}\d(?!\w)")
_ROLE_PATTERN = re.compile(
    r"\b(?:(?:senior|junior|lead|principal|staff|associate|chief)\s+)?"
    r"(?:(?:ai(?:/ml)?|ml|nlp|data|software|frontend|back-end|backend|full\s+stack|"
    r"cloud|devops|machine\s+learning|research|product|project|"
    r"business|security|network|database)\s+){0,2}"
    r"(?:engineer|developer|analyst|scientist|manager|designer|consultant|"
    r"specialist|administrator|architect|recruiter|accountant|technician|"
    r"director|intern|writer|researcher)\b",
    flags=re.IGNORECASE,
)
_EDUCATION_PATTERNS = (
    ("Ph.D.", r"\bph\.?\s*d\.?\b"),
    ("M.Tech", r"\bm\.?\s*tech\b"),
    ("M.Sc.", r"\bm\.?\s*sc\b"),
    ("MBA", r"\bmba\b"),
    ("B.Tech", r"\bb\.?\s*tech\b"),
    ("B.E.", r"\bb\.?\s*e\.?\b"),
    ("B.Sc.", r"\bb\.?\s*sc\b"),
    ("Bachelor's degree", r"\bbachelor(?:'s)?\b"),
    ("Master's degree", r"\bmaster(?:'s)?\b"),
    (
        "Computer Science",
        r"\b(?:bachelor|master)(?:'s)?(?:\s+degree)?\s+in\s+computer science\b"
        r"|\b(?:b\.?\s*tech|b\.?\s*sc|m\.?\s*tech|m\.?\s*sc)"
        r"\s+(?:in\s+)?computer science\b",
    ),
    (
        "Engineering",
        r"\b(?:bachelor|master)(?:'s)?(?:\s+degree)?\s+in\s+engineering\b"
        r"|\b(?:b\.?\s*tech|b\.?\s*e\.?)\s+(?:in\s+)?engineering\b",
    ),
)
_NAME_HEADINGS = {
    "resume",
    "curriculum vitae",
    "cv",
    "professional summary",
    "summary",
    "profile",
    "contact",
    "job description",
    "requirements",
}
_NON_ORGANIZATION_TERMS = _NAME_HEADINGS | {
    "education",
    "work experience",
    "professional experience",
    "employment history",
    "experience",
    "skills",
    "projects",
    "certifications",
    "languages",
    "publications",
    "volunteer",
    "references",
    "computer science",
}
_WORK_SECTION_PATTERN = re.compile(
    r"^\s*(?:work\s+experience|professional\s+experience|employment\s+history|"
    r"experience)\s*:?\s*$",
    flags=re.IGNORECASE,
)
_OTHER_SECTION_PATTERN = re.compile(
    r"^\s*(?:education|skills?|projects?|certifications?|professional\s+summary|"
    r"summary|profile|languages|publications|volunteer(?:ing)?|references)"
    r"\s*:?\s*$",
    flags=re.IGNORECASE,
)


@lru_cache(maxsize=1)
def _load_spacy_pipeline():
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        return spacy.blank("en")


def spacy_ner_available() -> bool:
    """Return whether the installed spaCy pipeline includes named entities."""
    return "ner" in _load_spacy_pipeline().pipe_names


def extract_experience_years(text: str) -> float | None:
    """Extract an explicitly stated total experience duration, if present."""
    if not text:
        return None

    match = _EXPERIENCE_PATTERN.search(text)
    if match is None:
        match = _REVERSED_EXPERIENCE_PATTERN.search(text)
    if match is None:
        return None

    return float(match.group("years"))


def _plausible_name(value: str, skill_names: set[str]) -> str | None:
    candidate = re.split(r"\s+[|–—-]\s+", value.strip(), maxsplit=1)[0].strip(" ,:|")
    if (
        candidate.casefold() in _NAME_HEADINGS
        or candidate.casefold() in skill_names
        or _ROLE_PATTERN.search(candidate)
    ):
        return None

    parts = candidate.split()
    if not 2 <= len(parts) <= 4:
        return None
    if not all(re.fullmatch(r"[A-Za-z][A-Za-z'.-]*", part) for part in parts):
        return None
    return candidate


def _extract_candidate_name(text: str, doc, skill_names: set[str]) -> str | None:
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    name = _plausible_name(first_line, skill_names)
    if name:
        return name

    for entity in doc.ents:
        if entity.label_ == "PERSON":
            name = _plausible_name(entity.text, skill_names)
            if name:
                return name
    return None


def _extract_phone(text: str) -> str | None:
    for match in _PHONE_PATTERN.finditer(text):
        digits = re.sub(r"\D", "", match.group())
        if 9 <= len(digits) <= 15:
            return match.group().strip()
    return None


def extract_job_titles(text: str) -> list[str]:
    """Find common role titles using conservative title-keyword patterns."""
    found: list[str] = []
    for line in text.splitlines():
        for match in _ROLE_PATTERN.finditer(line):
            title = re.sub(r"\s+", " ", match.group()).strip(" -|,")
            if title and title.casefold() not in {item.casefold() for item in found}:
                found.append(title)
    return found[:8]


def extract_work_experience(text: str) -> str | None:
    """Return the explicitly headed work-history section, when present."""
    lines = text.splitlines()
    start = next(
        (index for index, line in enumerate(lines) if _WORK_SECTION_PATTERN.match(line)),
        None,
    )
    if start is None:
        return None

    section_lines = []
    for line in lines[start + 1 :]:
        if _OTHER_SECTION_PATTERN.match(line):
            break
        section_lines.append(line)
    section = "\n".join(section_lines).strip()
    return section or None


def extract_resume_details(
    text: str,
    skill_catalog: list[str] | None = None,
) -> dict:
    """Extract contact, education, role, organization, and experience details."""
    nlp = _load_spacy_pipeline()
    doc = nlp(text[:15000])
    known_skills = skill_catalog if skill_catalog is not None else load_skill_catalog()
    skill_names = {skill.casefold() for skill in known_skills}

    emails = _EMAIL_PATTERN.findall(text)
    education = [
        label
        for label, pattern in _EDUCATION_PATTERNS
        if re.search(pattern, text, flags=re.IGNORECASE)
    ]
    organizations = []
    if "ner" in nlp.pipe_names:
        organization_keys: set[str] = set()
        for entity in doc.ents:
            if entity.label_ != "ORG":
                continue
            organization = re.sub(r"\s+", " ", entity.text.splitlines()[0]).strip(" ,:;|-")
            organization_key = organization.casefold()
            if (
                organization
                and organization_key not in skill_names
                and organization_key not in _NON_ORGANIZATION_TERMS
                and not _ROLE_PATTERN.search(organization)
                and organization_key not in organization_keys
            ):
                organizations.append(organization)
                organization_keys.add(organization_key)
            if len(organizations) == 8:
                break

    return {
        "candidate_name": _extract_candidate_name(text, doc, skill_names),
        "email": emails[0] if emails else None,
        "phone": _extract_phone(text),
        "experience_years": extract_experience_years(text),
        "work_experience": extract_work_experience(text),
        "education": education,
        "job_titles": extract_job_titles(text),
        "organizations": organizations,
    }
