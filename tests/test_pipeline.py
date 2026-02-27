"""
test_pipeline.py
----------------
Tests for each module in the UNIPREP AI matching pipeline.
Runs without requiring sentence-transformers (uses fake vectors for embedding tests).
"""

import math
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
from src.parser.cv_parser import CVParser, ParsedCV
from src.parser.jd_parser import JDParser, ParsedJD
from src.matching.matcher import Matcher, cosine_similarity, keyword_overlap_score
from src.ranking.ranker import Ranker, CandidateSignals


# ── Helpers ──

def fake_vec(seed=0, n=384):
    """Deterministic fake unit vector for testing without loading model."""
    import random
    random.seed(seed)
    v = [random.gauss(0, 1) for _ in range(n)]
    norm = math.sqrt(sum(x**2 for x in v))
    return [x / norm for x in v]


# ────────────────────────────────────────────────────────────────────
class TestCVParser(unittest.TestCase):

    def setUp(self):
        self.parser = CVParser()
        self.sample = """
        Jane Doe | jane.doe@email.com | +971-55-987-6543 | Dubai, UAE
        Senior Python Developer with 7 years of experience.
        Skills: Python, FastAPI, Docker, AWS, PostgreSQL, Machine Learning
        Education: B.Sc. Computer Science, IIT Bombay (2016)
        """

    def test_email_extraction(self):
        result = self.parser.parse(self.sample)
        self.assertEqual(result.email, "jane.doe@email.com")

    def test_phone_extraction(self):
        result = self.parser.parse(self.sample)
        self.assertIsNotNone(result.phone)

    def test_location_extraction(self):
        result = self.parser.parse(self.sample)
        self.assertEqual(result.location, "Dubai")

    def test_experience_extraction(self):
        result = self.parser.parse(self.sample)
        self.assertEqual(result.experience_years, 7)

    def test_skills_extraction(self):
        result = self.parser.parse(self.sample)
        self.assertIn("python", result.skills)
        self.assertIn("docker", result.skills)
        self.assertIn("aws", result.skills)

    def test_embedding_text_not_empty(self):
        result = self.parser.parse(self.sample)
        emb_text = result.to_embedding_text()
        self.assertTrue(len(emb_text) > 0)
        self.assertIn("python", emb_text.lower())


# ────────────────────────────────────────────────────────────────────
class TestJDParser(unittest.TestCase):

    def setUp(self):
        self.parser = JDParser()
        self.sample = """
        Senior Python Developer – 5+ Years – Dubai – Immediate Joiner
        Required: Python, FastAPI, Docker, AWS, PostgreSQL
        Location: Dubai | Visa sponsorship available
        """

    def test_location_extraction(self):
        result = self.parser.parse(self.sample)
        self.assertEqual(result.location, "Dubai")

    def test_experience_extraction(self):
        result = self.parser.parse(self.sample)
        self.assertEqual(result.min_experience_years, 5)

    def test_skills_extraction(self):
        result = self.parser.parse(self.sample)
        self.assertIn("python", result.required_skills)
        self.assertIn("fastapi", result.required_skills)

    def test_immediate_joiner_flag(self):
        result = self.parser.parse(self.sample)
        self.assertTrue(result.immediate_joiner)

    def test_visa_flag(self):
        result = self.parser.parse(self.sample)
        self.assertTrue(result.visa_required)


# ────────────────────────────────────────────────────────────────────
class TestMatcher(unittest.TestCase):

    def setUp(self):
        self.matcher = Matcher()
        self.jd_vec = fake_vec(seed=0)
        self.jd_skills = ["python", "fastapi", "docker"]
        self.candidates = [
            {"id": "c1", "vector": fake_vec(1), "skills": ["python", "fastapi", "docker"],
             "location": "Dubai", "experience_years": 6, "available": True},
            {"id": "c2", "vector": fake_vec(2), "skills": ["javascript", "react"],
             "location": "London", "experience_years": 4, "available": True},
            {"id": "c3", "vector": fake_vec(3), "skills": ["python"],
             "location": "Dubai", "experience_years": 2, "available": True},  # fails min years
        ]

    def test_cosine_similarity_same_vector(self):
        v = fake_vec(42)
        score = cosine_similarity(v, v)
        self.assertAlmostEqual(score, 1.0, places=5)

    def test_hard_filter_location(self):
        results = self.matcher.match(self.jd_vec, self.jd_skills, "Dubai", 5, self.candidates)
        c2 = next(r for r in results if r.candidate_id == "c2")
        self.assertFalse(c2.passed_hard_filters)

    def test_hard_filter_experience(self):
        results = self.matcher.match(self.jd_vec, self.jd_skills, "Dubai", 5, self.candidates)
        c3 = next(r for r in results if r.candidate_id == "c3")
        self.assertFalse(c3.passed_hard_filters)

    def test_c1_passes_filters(self):
        results = self.matcher.match(self.jd_vec, self.jd_skills, "Dubai", 5, self.candidates)
        c1 = next(r for r in results if r.candidate_id == "c1")
        self.assertTrue(c1.passed_hard_filters)

    def test_keyword_overlap(self):
        score, matched, missing = keyword_overlap_score(
            ["python", "docker", "fastapi"], ["python", "docker"]
        )
        self.assertAlmostEqual(score, 2/3, places=5)
        self.assertIn("python", matched)
        self.assertIn("fastapi", missing)

    def test_results_sorted_by_score(self):
        results = self.matcher.match(self.jd_vec, self.jd_skills, None, 0, self.candidates)
        passed = [r for r in results if r.passed_hard_filters]
        scores = [r.final_score for r in passed]
        self.assertEqual(scores, sorted(scores, reverse=True))


# ────────────────────────────────────────────────────────────────────
class TestRanker(unittest.TestCase):

    def setUp(self):
        self.ranker = Ranker()
        self.candidates = [
            CandidateSignals("c1", match_score=0.85, last_active_days=1,
                             profile_completeness=0.95, response_rate=0.90,
                             has_profile_photo=True, has_summary=True),
            CandidateSignals("c2", match_score=0.92, last_active_days=60,
                             profile_completeness=0.40, response_rate=0.20,
                             has_profile_photo=False, has_summary=False),
            CandidateSignals("c3", match_score=0.78, last_active_days=3,
                             profile_completeness=0.90, response_rate=0.85,
                             has_profile_photo=True, has_summary=True),
        ]

    def test_ranks_assigned(self):
        results = self.ranker.rank(self.candidates)
        ranks = [r.rank for r in results]
        self.assertEqual(sorted(ranks), [1, 2, 3])

    def test_active_candidate_beats_inactive_high_match(self):
        """c1 should beat c2 even though c2 has higher semantic match."""
        results = self.ranker.rank(self.candidates)
        rank_c1 = next(r for r in results if r.candidate_id == "c1").rank
        rank_c2 = next(r for r in results if r.candidate_id == "c2").rank
        self.assertLess(rank_c1, rank_c2)

    def test_recency_decay(self):
        r = self.ranker
        self.assertAlmostEqual(r._recency_score(0), 1.0, places=3)
        self.assertLess(r._recency_score(30), 0.3)
        self.assertLess(r._recency_score(60), r._recency_score(30))

    def test_match_reason_not_empty(self):
        results = self.ranker.rank(self.candidates)
        for r in results:
            self.assertTrue(len(r.match_reason) > 0)


# ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  UNIPREP AI Pipeline — Test Suite")
    print("=" * 60)
    unittest.main(verbosity=2)
