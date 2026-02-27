"""
matcher.py
----------
Matches a Job Description against stored CV vectors.

Strategy: Hybrid Search
  1. Hard filters  — eliminate candidates who can't do the job (location, visa, years)
  2. Semantic match — cosine similarity between JD and CV embeddings
  3. Keyword boost  — BM25-style exact match bonus for critical skills

Why hybrid?
  Pure embeddings miss exact requirements ("must have Kubernetes" might match
  someone who wrote "container orchestration" which is semantically close but
  not actually the same experience). Keyword layer catches those hard constraints.
"""

import math
from typing import List, Dict, Any, Optional
from dataclasses import dataclass


@dataclass
class MatchResult:
    candidate_id: str
    semantic_score: float       # 0.0 – 1.0
    keyword_score: float        # 0.0 – 1.0
    final_score: float          # weighted combination
    matched_skills: List[str]
    missing_skills: List[str]
    passed_hard_filters: bool
    filter_fail_reason: Optional[str] = None


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """
    Compute cosine similarity between two vectors.
    Since sentence-transformers returns normalized vectors,
    this is just the dot product.
    """
    if len(vec_a) != len(vec_b):
        raise ValueError(f"Vector dimension mismatch: {len(vec_a)} vs {len(vec_b)}")
    return sum(a * b for a, b in zip(vec_a, vec_b))


def keyword_overlap_score(jd_skills: List[str], cv_skills: List[str]) -> tuple:
    """Returns (score 0-1, matched_skills, missing_skills)."""
    if not jd_skills:
        return 1.0, [], []
    jd_set = set(s.lower() for s in jd_skills)
    cv_set = set(s.lower() for s in cv_skills)
    matched = list(jd_set & cv_set)
    missing = list(jd_set - cv_set)
    score = len(matched) / len(jd_set)
    return score, matched, missing


class Matcher:
    """
    Core matching engine.

    In production this would call Pinecone/Weaviate for ANN search
    instead of brute-force cosine similarity over all candidates.
    This prototype demonstrates the logic with in-memory data.
    """

    SEMANTIC_WEIGHT = 0.60
    KEYWORD_WEIGHT  = 0.40

    def match(
        self,
        jd_vector: List[float],
        jd_skills: List[str],
        jd_location: Optional[str],
        jd_min_years: int,
        candidates: List[Dict[str, Any]],
    ) -> List[MatchResult]:
        """
        Match a JD against a list of candidate profiles.

        Each candidate dict should have:
          - id: str
          - vector: List[float]
          - skills: List[str]
          - location: str
          - experience_years: int
          - available: bool
        """
        results = []

        for candidate in candidates:
            # ── Step 1: Hard filters ──
            passed, reason = self._hard_filter(
                candidate, jd_location, jd_min_years
            )

            if not passed:
                results.append(MatchResult(
                    candidate_id=candidate["id"],
                    semantic_score=0.0,
                    keyword_score=0.0,
                    final_score=0.0,
                    matched_skills=[],
                    missing_skills=jd_skills,
                    passed_hard_filters=False,
                    filter_fail_reason=reason
                ))
                continue

            # ── Step 2: Semantic similarity ──
            semantic = cosine_similarity(jd_vector, candidate["vector"])

            # ── Step 3: Keyword overlap ──
            kw_score, matched, missing = keyword_overlap_score(
                jd_skills, candidate.get("skills", [])
            )

            # ── Step 4: Weighted final score ──
            final = (self.SEMANTIC_WEIGHT * semantic) + (self.KEYWORD_WEIGHT * kw_score)

            results.append(MatchResult(
                candidate_id=candidate["id"],
                semantic_score=round(semantic, 4),
                keyword_score=round(kw_score, 4),
                final_score=round(final, 4),
                matched_skills=matched,
                missing_skills=missing,
                passed_hard_filters=True
            ))

        # Sort by final score descending
        results.sort(key=lambda r: r.final_score, reverse=True)
        return results

    def _hard_filter(
        self, candidate: Dict, required_location: Optional[str], min_years: int
    ) -> tuple:
        """Returns (passed: bool, reason: str)."""
        if not candidate.get("available", True):
            return False, "Not available"
        if min_years and candidate.get("experience_years", 0) < min_years:
            return False, f"Needs {min_years}+ years, has {candidate.get('experience_years', 0)}"
        if required_location:
            loc = candidate.get("location", "").lower()
            if required_location.lower() not in loc and "remote" not in loc:
                return False, f"Location mismatch: {candidate.get('location')} vs {required_location}"
        return True, ""


# ── Quick demo ──
if __name__ == "__main__":
    # Simulate with fake vectors (in real use, these come from the embedder)
    import random
    random.seed(42)

    def fake_vec(n=384):
        v = [random.gauss(0, 1) for _ in range(n)]
        norm = math.sqrt(sum(x**2 for x in v))
        return [x / norm for x in v]

    jd_vec = fake_vec()
    candidates = [
        {"id": "c1", "vector": fake_vec(), "skills": ["python", "fastapi", "docker"],
         "location": "Dubai", "experience_years": 6, "available": True},
        {"id": "c2", "vector": fake_vec(), "skills": ["python", "django"],
         "location": "London", "experience_years": 4, "available": True},
        {"id": "c3", "vector": fake_vec(), "skills": ["python", "fastapi", "aws", "docker"],
         "location": "Dubai", "experience_years": 7, "available": True},
    ]

    matcher = Matcher()
    results = matcher.match(jd_vec, ["python", "fastapi", "docker"], "Dubai", 5, candidates)

    print("Match Results:")
    for r in results:
        if r.passed_hard_filters:
            print(f"  {r.candidate_id}: final={r.final_score:.3f} "
                  f"(semantic={r.semantic_score:.3f}, keyword={r.keyword_score:.3f}) "
                  f"matched={r.matched_skills}")
        else:
            print(f"  {r.candidate_id}: FILTERED — {r.filter_fail_reason}")
