import csv
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SKILLS_PATH = PROJECT_ROOT / "data" / "skills.csv"


def load_skill_catalog(csv_path: str | Path | None = None) -> list[str]:
    """Load canonical skill names from the editable CSV catalog."""
    path = Path(csv_path) if csv_path else DEFAULT_SKILLS_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Skill catalog was not found: {path}")

    skills: list[str] = []
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or "skill" not in reader.fieldnames:
            raise ValueError("The skill catalog must contain a 'skill' column.")
        seen: set[str] = set()
        for row in reader:
            skill = (row.get("skill") or "").strip()
            if skill and skill.casefold() not in seen:
                skills.append(skill)
                seen.add(skill.casefold())

    return skills


def extract_skills(text: str, skills: list[str] | None = None) -> list[str]:
    """Return catalog skills found as whole terms in the supplied text."""
    if not text or not text.strip():
        return []

    catalog = skills if skills is not None else load_skill_catalog()
    matches = []
    for skill in catalog:
        pattern = rf"(?<![A-Za-z0-9]){re.escape(skill)}(?![A-Za-z0-9])"
        if re.search(pattern, text, flags=re.IGNORECASE):
            matches.append(skill)

    return sorted(matches, key=str.casefold)
