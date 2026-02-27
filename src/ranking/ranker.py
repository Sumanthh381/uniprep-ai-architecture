"""
ranker.py
---------
Re-ranks matched candidates using multiple signals beyond just semantic similarity.

Ranking formula:
  final_score = (0.60 × match_score)
              + (0.20 × recency_score)
              + (0.10 × profile_completeness)
              + (0.10 × engagement_score)

Why multi-signal?
  A candidate can be a great semantic match but inactive for 6 months.
  Surfacing them wastes the employer's credit. Recency and engagement
  signals push active, available candidates to the top.
"""

from dataclasses import dataclass
from typing import List, Optional
from datetime import datetime, timedelta


@dataclass
class CandidateSignals:
    candidate_id: str
    match_score: float          # from Matcher (0-1)
    last_active_days: int       # days since last login
    profile_completeness: float # 0-1 (photo, summary, all fields filled)
    response_rate: float        # 0-1 (how often they reply to messages)
    has_profile_photo: bool
    has_summary: bool


@dataclass
class RankedCandidate:
    candidate_id: str
    rank: int
    final_score: float
    match_score: float
    recency_score: float
    completeness_score: float
    engagement_score: float
    match_reason: str           # human-readable explanation


class Ranker:
    """
    Multi-signal ranker that takes Matcher output and applies
    additional quality signals to produce a final ranked list.
    """

    WEIGHTS = {
        "match":       0.60,
        "recency":     0.20,
        "completeness": 0.10,
        "engagement":  0.10,
    }

    def rank(self, candidates: List[CandidateSignals]) -> List[RankedCandidate]:
        """
        Rank a list of candidates by their combined signal score.
        Returns list sorted best → worst.
        """
        scored = []
        for c in candidates:
            recency    = self._recency_score(c.last_active_days)
            completeness = c.profile_completeness
            engagement = c.response_rate

            final = (
                self.WEIGHTS["match"]        * c.match_score +
                self.WEIGHTS["recency"]      * recency +
                self.WEIGHTS["completeness"] * completeness +
                self.WEIGHTS["engagement"]   * engagement
            )

            scored.append(RankedCandidate(
                candidate_id=c.candidate_id,
                rank=0,  # assigned after sort
                final_score=round(final, 4),
                match_score=round(c.match_score, 4),
                recency_score=round(recency, 4),
                completeness_score=round(completeness, 4),
                engagement_score=round(engagement, 4),
                match_reason=self._generate_reason(c, final)
            ))

        scored.sort(key=lambda r: r.final_score, reverse=True)
        for i, r in enumerate(scored):
            r.rank = i + 1

        return scored

    def _recency_score(self, days_since_active: int) -> float:
        """
        Decay function: active today = 1.0, active 30+ days ago = ~0.1
        Uses exponential decay so recent activity matters a lot more.
        """
        if days_since_active <= 0:
            return 1.0
        # Half-life of ~10 days
        import math
        return round(math.exp(-0.07 * days_since_active), 4)

    def _generate_reason(self, c: CandidateSignals, score: float) -> str:
        """Generate a short human-readable match reason for the employer."""
        reasons = []
        if c.match_score >= 0.75:
            reasons.append("Strong skill match")
        elif c.match_score >= 0.50:
            reasons.append("Good skill overlap")
        if c.last_active_days <= 3:
            reasons.append("active recently")
        if c.profile_completeness >= 0.9:
            reasons.append("complete profile")
        if c.response_rate >= 0.8:
            reasons.append("high response rate")
        return " · ".join(reasons) if reasons else "Potential match"


# ── Quick demo ──
if __name__ == "__main__":
    candidates = [
        CandidateSignals("c1", match_score=0.82, last_active_days=1,
                         profile_completeness=0.95, response_rate=0.90,
                         has_profile_photo=True, has_summary=True),
        CandidateSignals("c2", match_score=0.91, last_active_days=45,
                         profile_completeness=0.60, response_rate=0.30,
                         has_profile_photo=False, has_summary=False),
        CandidateSignals("c3", match_score=0.78, last_active_days=5,
                         profile_completeness=0.88, response_rate=0.75,
                         has_profile_photo=True, has_summary=True),
    ]

    ranker = Ranker()
    results = ranker.rank(candidates)

    print("Ranked Candidates:")
    for r in results:
        print(f"  #{r.rank} {r.candidate_id}: {r.final_score:.3f} — {r.match_reason}")
        print(f"       match={r.match_score} | recency={r.recency_score} | "
              f"completeness={r.completeness_score} | engagement={r.engagement_score}")
