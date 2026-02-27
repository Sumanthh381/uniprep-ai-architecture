"""
recommender.py
--------------
Orchestrates the full pipeline: parse → embed → match → rank → recommend.
This is the top-level module that ties everything together.

In production this would be called by a background worker (Celery task)
triggered whenever a new Job Description is posted.
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict


@dataclass
class Recommendation:
    candidate_id: str
    rank: int
    final_score: float
    match_reason: str
    matched_skills: List[str]
    missing_skills: List[str]
    preview: Dict[str, Any]     # anonymised preview shown before employer buys


class Recommender:
    """
    Full pipeline orchestrator.

    Usage:
        rec = Recommender()
        results = rec.recommend(jd_text, candidate_pool, top_n=10)
    """

    def __init__(self):
        # Lazy imports so modules load only when needed
        self._parser_jd   = None
        self._parser_cv   = None
        self._embedder    = None
        self._matcher     = None
        self._ranker      = None

    def _load_components(self):
        from src.parser.jd_parser import JDParser
        from src.parser.cv_parser import CVParser
        from src.embeddings.embedder import Embedder
        from src.matching.matcher import Matcher
        from src.ranking.ranker import Ranker

        self._parser_jd = JDParser()
        self._parser_cv = CVParser()
        self._embedder  = Embedder()
        self._matcher   = Matcher()
        self._ranker    = Ranker()

    def recommend(
        self,
        jd_text: str,
        candidate_pool: List[Dict[str, Any]],
        top_n: int = 10
    ) -> List[Recommendation]:
        """
        Full pipeline:
          1. Parse JD
          2. Embed JD
          3. Match against candidate vectors (hard filter + semantic + keyword)
          4. Rank by multi-signal scoring
          5. Return top_n as Recommendation objects

        candidate_pool items expected keys:
          id, raw_cv_text (optional), vector (optional), skills,
          location, experience_years, available, last_active_days,
          profile_completeness, response_rate, name (for preview)
        """
        if not self._parser_jd:
            self._load_components()

        # Step 1: Parse JD
        parsed_jd = self._parser_jd.parse(jd_text)

        # Step 2: Embed JD
        jd_embedding = self._embedder.embed(parsed_jd.to_embedding_text())

        # Step 3: Match
        from src.ranking.ranker import CandidateSignals
        match_results = self._matcher.match(
            jd_vector=jd_embedding,
            jd_skills=parsed_jd.required_skills,
            jd_location=parsed_jd.location,
            jd_min_years=parsed_jd.min_experience_years,
            candidates=candidate_pool
        )

        # Keep only candidates who passed hard filters
        passed = [r for r in match_results if r.passed_hard_filters]

        # Step 4: Rank
        signals = []
        match_map = {r.candidate_id: r for r in passed}

        for r in passed:
            c = next((x for x in candidate_pool if x["id"] == r.candidate_id), {})
            signals.append(CandidateSignals(
                candidate_id=r.candidate_id,
                match_score=r.final_score,
                last_active_days=c.get("last_active_days", 30),
                profile_completeness=c.get("profile_completeness", 0.5),
                response_rate=c.get("response_rate", 0.5),
                has_profile_photo=c.get("has_photo", False),
                has_summary=c.get("has_summary", False),
            ))

        ranked = self._ranker.rank(signals)

        # Step 5: Build Recommendation objects (top_n only)
        recommendations = []
        for r in ranked[:top_n]:
            candidate = next((x for x in candidate_pool if x["id"] == r.candidate_id), {})
            match_data = match_map.get(r.candidate_id)

            recommendations.append(Recommendation(
                candidate_id=r.candidate_id,
                rank=r.rank,
                final_score=r.final_score,
                match_reason=r.match_reason,
                matched_skills=match_data.matched_skills if match_data else [],
                missing_skills=match_data.missing_skills if match_data else [],
                preview=self._build_preview(candidate, r.final_score)
            ))

        return recommendations

    def _build_preview(self, candidate: Dict, score: float) -> Dict:
        """
        Anonymised preview shown to employer BEFORE they spend a credit.
        Reveals enough to show value, but not full contact details.
        """
        return {
            "match_score_pct": round(score * 100, 1),
            "experience_years": candidate.get("experience_years"),
            "location": candidate.get("location"),
            "top_skills": candidate.get("skills", [])[:5],
            "active_recently": candidate.get("last_active_days", 99) <= 7,
        }


if __name__ == "__main__":
    print("Recommender module — run via the FastAPI server or tests/test_pipeline.py")
