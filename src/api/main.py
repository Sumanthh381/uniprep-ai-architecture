"""
main.py
-------
FastAPI application exposing the UNIPREP AI matching pipeline as REST endpoints.

Endpoints:
  POST /parse/cv          - Parse a raw CV text
  POST /parse/jd          - Parse a raw Job Description
  POST /match             - Match a JD against a candidate pool
  GET  /health            - Health check
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Dict, Any

app = FastAPI(
    title="UNIPREP AI Matching API",
    description="CV → Parse → Embed → Match → Rank → Recommend",
    version="1.0.0"
)

# ── Request / Response Models ──

class CVParseRequest(BaseModel):
    raw_text: str

class JDParseRequest(BaseModel):
    raw_text: str

class Candidate(BaseModel):
    id: str
    skills: List[str] = []
    location: Optional[str] = None
    experience_years: int = 0
    available: bool = True
    last_active_days: int = 30
    profile_completeness: float = 0.5
    response_rate: float = 0.5
    # In production: vector is pre-computed and fetched from vector DB
    # Here we accept raw CV text and embed on-the-fly for demo
    raw_cv_text: Optional[str] = None

class MatchRequest(BaseModel):
    jd_text: str
    candidates: List[Candidate]
    top_n: int = 10

class MatchResponse(BaseModel):
    candidate_id: str
    rank: int
    final_score: float
    match_reason: str
    matched_skills: List[str]
    missing_skills: List[str]
    preview: Dict[str, Any]


# ── Endpoints ──

@app.get("/health")
def health():
    return {"status": "ok", "service": "UNIPREP AI Matching API"}


@app.post("/parse/cv")
def parse_cv(req: CVParseRequest):
    """Extract structured information from a raw CV."""
    from src.parser.cv_parser import CVParser
    parser = CVParser()
    result = parser.parse(req.raw_text)
    return {
        "email": result.email,
        "phone": result.phone,
        "location": result.location,
        "experience_years": result.experience_years,
        "skills": result.skills,
        "embedding_text": result.to_embedding_text()
    }


@app.post("/parse/jd")
def parse_jd(req: JDParseRequest):
    """Extract structured requirements from a Job Description."""
    from src.parser.jd_parser import JDParser
    parser = JDParser()
    result = parser.parse(req.raw_text)
    return {
        "location": result.location,
        "min_experience_years": result.min_experience_years,
        "required_skills": result.required_skills,
        "immediate_joiner": result.immediate_joiner,
        "visa_required": result.visa_required,
        "embedding_text": result.to_embedding_text()
    }


@app.post("/match", response_model=List[MatchResponse])
def match_candidates(req: MatchRequest):
    """
    Full pipeline: parse JD → embed → match → rank → return top N.

    In production:
      - Candidates are fetched from vector DB, not passed in the request
      - Embeddings are pre-computed and cached
      - This endpoint would be called by a background worker, not the frontend
    """
    if not req.candidates:
        raise HTTPException(status_code=400, detail="No candidates provided")
    if req.top_n < 1 or req.top_n > 100:
        raise HTTPException(status_code=400, detail="top_n must be between 1 and 100")

    from src.recommendation.recommender import Recommender

    recommender = Recommender()
    pool = [c.dict() for c in req.candidates]

    try:
        results = recommender.recommend(req.jd_text, pool, top_n=req.top_n)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return [
        MatchResponse(
            candidate_id=r.candidate_id,
            rank=r.rank,
            final_score=r.final_score,
            match_reason=r.match_reason,
            matched_skills=r.matched_skills,
            missing_skills=r.missing_skills,
            preview=r.preview
        )
        for r in results
    ]


# ── Run locally ──
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=True)
