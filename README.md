# 🌐 UNIPREP — AI Matching System Architecture

> **Designed as part of the UNIPREP AI Team Member application.**  
> This repository demonstrates the high-level architecture and prototype implementation of an AI-powered CV-to-Job matching pipeline.

---

## 📌 Problem Statement

Build a system that takes a candidate's CV, parses it, converts it into a semantic embedding, stores it efficiently, and matches it against job descriptions — then ranks and recommends the best candidates to employers.

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        UNIPREP AI PIPELINE                          │
└─────────────────────────────────────────────────────────────────────┘

  [Candidate]                                      [Employer]
      │                                                │
      ▼                                                ▼
┌──────────────┐                            ┌──────────────────┐
│  CV Upload   │                            │  Job Description │
│  (S3/Cloud)  │                            │  Posted          │
└──────┬───────┘                            └────────┬─────────┘
       │  async trigger                              │  async trigger
       ▼                                             ▼
┌──────────────┐                            ┌──────────────────┐
│  CV Parser   │                            │  JD Parser       │
│  (spaCy/LLM) │                            │  (spaCy/LLM)     │
│              │                            │                  │
│ • Skills     │                            │ • Required skills│
│ • Experience │                            │ • Experience req │
│ • Location   │                            │ • Location       │
│ • Education  │                            │ • Salary range   │
└──────┬───────┘                            └────────┬─────────┘
       │                                             │
       ▼                                             ▼
┌──────────────────────────────────────────────────────────────┐
│                    Embedding Model                           │
│              (sentence-transformers / OpenAI)                │
│                                                              │
│   text → [0.23, -0.81, 0.44, ... 768 dimensions]           │
└──────────────────────┬───────────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────────┐
│                   Vector Database                            │
│                  (Pinecone / Weaviate)                       │
│                                                              │
│   CV vectors  ──────────────────────  JD vectors            │
│   + metadata                          + metadata             │
└──────────────────────┬───────────────────────────────────────┘
                       │  nearest-neighbour search
                       ▼
┌──────────────────────────────────────────────────────────────┐
│                   Matching Engine                            │
│                                                              │
│   • Cosine similarity score                                  │
│   • Hard filter: location, visa, availability                │
│   • Hybrid: semantic + keyword                               │
└──────────────────────┬───────────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────────┐
│                   Ranking Layer                              │
│                                                              │
│   • Semantic match score (60%)                               │
│   • Recency / activity signals (20%)                         │
│   • Profile completeness (10%)                               │
│   • Engagement history (10%)                                 │
└──────────────────────┬───────────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────────┐
│               Recommendation API                             │
│                                                              │
│   GET /api/match?job_id=xxx                                  │
│   → Top N candidates with match score + reason              │
└──────────────────────────────────────────────────────────────┘
```

---

## 📁 Repository Structure

```
uniprep-ai-architecture/
│
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── .env.example                 # Environment variables template
│
├── src/
│   ├── parser/
│   │   ├── cv_parser.py         # CV text extraction & structuring
│   │   └── jd_parser.py         # Job description parser
│   │
│   ├── embeddings/
│   │   └── embedder.py          # Text → vector embedding
│   │
│   ├── matching/
│   │   └── matcher.py           # Cosine similarity + hybrid search
│   │
│   ├── ranking/
│   │   └── ranker.py            # Multi-signal ranking logic
│   │
│   ├── recommendation/
│   │   └── recommender.py       # Top-N candidate recommendation
│   │
│   └── api/
│       └── main.py              # FastAPI endpoints
│
├── tests/
│   └── test_pipeline.py         # Unit tests for each module
│
├── diagrams/
│   └── architecture.md          # Extended architecture notes
│
└── docs/
    └── design_decisions.md      # Why each tech was chosen
```

---

## ⚙️ Tech Stack

| Layer | Technology | Why |
|---|---|---|
| CV Parsing | spaCy + regex | Fast, lightweight, handles structured extraction |
| Embeddings | `sentence-transformers` | Free, runs locally, good semantic accuracy |
| Vector DB | Pinecone | Managed, scalable, supports metadata filtering |
| Matching | Cosine similarity + BM25 | Hybrid covers semantic + exact match |
| API | FastAPI | Async, fast, great for ML serving |
| Queue | Celery + Redis | Async processing so uploads don't block users |
| Storage | AWS S3 | Standard for file storage at scale |

---

## 🚀 How to Run (Prototype)

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/uniprep-ai-architecture.git
cd uniprep-ai-architecture

# 2. Install dependencies
pip install -r requirements.txt

# 3. Copy env template
cp .env.example .env

# 4. Run the API
uvicorn src.api.main:app --reload

# 5. Test the pipeline
python tests/test_pipeline.py
```

---

## 🔑 Key Design Decisions

- **Async processing**: CV parsing and embedding run in background workers (Celery), so the user gets instant upload confirmation and results populate later
- **Hybrid search**: Pure embeddings miss exact requirements (visa, tool names). BM25 keyword layer handles hard constraints, embeddings handle semantic similarity
- **Caching**: Embeddings are cached so the same CV uploaded twice doesn't cost two API calls
- **Metadata filtering**: Hard filters (location, visa, availability) run BEFORE the vector search to reduce cost and improve relevance

---

## 📄 Submission Context

This architecture was designed in response to Q17 of the UNIPREP AI Team Member questionnaire:

> *"Design a high-level architecture: CV Upload → Parsing → Embedding → Storage → Matching → Ranking → Recommendation"*

The full questionnaire responses are in [`docs/`](./docs/).
