"""
cv_parser.py
------------
Extracts structured information from raw CV text.
Uses regex patterns + spaCy NER for named entity recognition.
"""

import re
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ParsedCV:
    name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    location: Optional[str] = None
    skills: List[str] = field(default_factory=list)
    experience_years: int = 0
    education: List[str] = field(default_factory=list)
    raw_text: str = ""

    def to_embedding_text(self) -> str:
        """Flatten structured CV into a single string for embedding."""
        parts = []
        if self.skills:
            parts.append("Skills: " + ", ".join(self.skills))
        if self.experience_years:
            parts.append(f"Experience: {self.experience_years} years")
        if self.location:
            parts.append(f"Location: {self.location}")
        if self.education:
            parts.append("Education: " + ", ".join(self.education))
        return " | ".join(parts)


class CVParser:
    """
    Parses raw CV text into a structured ParsedCV object.

    In production, this would use a fine-tuned NER model or
    an LLM with structured output for higher accuracy.
    """

    SKILL_KEYWORDS = [
        "python", "javascript", "typescript", "react", "node", "sql",
        "postgresql", "mongodb", "docker", "kubernetes", "aws", "gcp",
        "azure", "machine learning", "deep learning", "nlp", "fastapi",
        "django", "flask", "tensorflow", "pytorch", "pandas", "scikit-learn"
    ]

    def __init__(self):
        self.email_pattern = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
        self.phone_pattern = re.compile(r"[\+]?[(]?[0-9]{1,4}[)]?[-\s\.]?[0-9]{2,4}[-\s\.]?[0-9]{2,4}[-\s\.]?[0-9]{2,6}")
        self.year_pattern = re.compile(r"(\d+)\+?\s*years?\s*(of\s+)?(experience|exp)", re.IGNORECASE)

    def parse(self, raw_text: str) -> ParsedCV:
        """Main entry point — parse raw text into structured CV."""
        cv = ParsedCV(raw_text=raw_text)
        text_lower = raw_text.lower()

        cv.email = self._extract_email(raw_text)
        cv.phone = self._extract_phone(raw_text)
        cv.experience_years = self._extract_experience_years(raw_text)
        cv.skills = self._extract_skills(text_lower)
        cv.location = self._extract_location(raw_text)

        return cv

    def _extract_email(self, text: str) -> Optional[str]:
        match = self.email_pattern.search(text)
        return match.group(0) if match else None

    def _extract_phone(self, text: str) -> Optional[str]:
        match = self.phone_pattern.search(text)
        return match.group(0) if match else None

    def _extract_experience_years(self, text: str) -> int:
        match = self.year_pattern.search(text)
        if match:
            return int(match.group(1))
        # Fallback: count work experience sections
        sections = len(re.findall(r"\b(20\d{2}|19\d{2})\b", text))
        return max(0, (sections // 2) * 1)  # rough estimate

    def _extract_skills(self, text_lower: str) -> List[str]:
        found = []
        for skill in self.SKILL_KEYWORDS:
            if skill in text_lower:
                found.append(skill)
        return found

    def _extract_location(self, text: str) -> Optional[str]:
        # Simple pattern — in production use NER
        location_pattern = re.compile(
            r"\b(Dubai|Abu Dhabi|Bangalore|Mumbai|Delhi|London|New York|Singapore|Remote)\b",
            re.IGNORECASE
        )
        match = location_pattern.search(text)
        return match.group(0) if match else None


# ── Quick test ──
if __name__ == "__main__":
    sample_cv = """
    John Smith
    john.smith@email.com | +971-50-123-4567 | Dubai, UAE

    Senior Python Developer with 6 years of experience building
    scalable backend systems. Proficient in Python, FastAPI, PostgreSQL,
    Docker, AWS, and Machine Learning pipelines.

    Education: B.Sc. Computer Science, University of Mumbai (2017)
    """

    parser = CVParser()
    result = parser.parse(sample_cv)
    print("Parsed CV:")
    print(f"  Email:       {result.email}")
    print(f"  Phone:       {result.phone}")
    print(f"  Location:    {result.location}")
    print(f"  Experience:  {result.experience_years} years")
    print(f"  Skills:      {result.skills}")
    print(f"\nEmbedding text:\n  {result.to_embedding_text()}")
