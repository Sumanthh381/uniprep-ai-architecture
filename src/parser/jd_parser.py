"""
jd_parser.py
------------
Extracts structured requirements from a Job Description.
"""

import re
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ParsedJD:
    title: Optional[str] = None
    location: Optional[str] = None
    required_skills: List[str] = field(default_factory=list)
    min_experience_years: int = 0
    employment_type: Optional[str] = None
    visa_required: bool = False
    immediate_joiner: bool = False
    raw_text: str = ""

    def to_embedding_text(self) -> str:
        """Flatten structured JD into a single string for embedding."""
        parts = []
        if self.title:
            parts.append(f"Role: {self.title}")
        if self.required_skills:
            parts.append("Required skills: " + ", ".join(self.required_skills))
        if self.min_experience_years:
            parts.append(f"Minimum experience: {self.min_experience_years} years")
        if self.location:
            parts.append(f"Location: {self.location}")
        return " | ".join(parts)


class JDParser:
    """
    Parses raw Job Description text into a structured ParsedJD object.
    """

    SKILL_KEYWORDS = [
        "python", "javascript", "typescript", "react", "node", "sql",
        "postgresql", "mongodb", "docker", "kubernetes", "aws", "gcp",
        "azure", "machine learning", "nlp", "fastapi", "django",
        "tensorflow", "pytorch", "pandas", "scikit-learn"
    ]

    def __init__(self):
        self.exp_pattern = re.compile(r"(\d+)\+?\s*[Yy]ears?|(\d+)\+?\s*YRS?", re.IGNORECASE)
        self.location_pattern = re.compile(
            r"\b(Dubai|Abu Dhabi|Bangalore|Mumbai|Delhi|London|New York|Singapore|Remote)\b",
            re.IGNORECASE
        )

    def parse(self, raw_text: str) -> ParsedJD:
        jd = ParsedJD(raw_text=raw_text)
        text_lower = raw_text.lower()

        jd.required_skills = self._extract_skills(text_lower)
        jd.min_experience_years = self._extract_experience(raw_text)
        jd.location = self._extract_location(raw_text)
        jd.immediate_joiner = "immediate" in text_lower or "immediate joiner" in text_lower
        jd.visa_required = "visa" in text_lower

        return jd

    def _extract_skills(self, text_lower: str) -> List[str]:
        return [s for s in self.SKILL_KEYWORDS if s in text_lower]

    def _extract_experience(self, text: str) -> int:
        match = self.exp_pattern.search(text)
        if match:
            return int(match.group(1) or match.group(2))
        return 0

    def _extract_location(self, text: str) -> Optional[str]:
        match = self.location_pattern.search(text)
        return match.group(0) if match else None


# ── Quick test ──
if __name__ == "__main__":
    sample_jd = """
    Senior Python Developer – 5+ Years – Dubai – Immediate Joiner

    We are looking for a Senior Python Developer with strong experience in
    FastAPI, PostgreSQL, Docker, and AWS. The ideal candidate should have
    5+ years of experience and be available to join immediately in Dubai.
    Visa sponsorship available.
    """

    parser = JDParser()
    result = parser.parse(sample_jd)
    print("Parsed JD:")
    print(f"  Location:        {result.location}")
    print(f"  Min experience:  {result.min_experience_years} years")
    print(f"  Required skills: {result.required_skills}")
    print(f"  Immediate:       {result.immediate_joiner}")
    print(f"  Visa required:   {result.visa_required}")
    print(f"\nEmbedding text:\n  {result.to_embedding_text()}")
