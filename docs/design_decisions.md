# Design Decisions

## Why sentence-transformers over OpenAI embeddings?
Free, runs locally, no API cost during development. In production, swap to `text-embedding-3-small` for better accuracy. The abstraction in `embedder.py` makes this a one-line change.

## Why Pinecone for vector storage?
Managed service, handles scaling, supports metadata filtering natively (so hard filters like location run inside the DB query, not in application code). Alternatives: Weaviate (self-hosted), pgvector (if already on Postgres).

## Why hybrid search instead of pure embeddings?
Embeddings capture meaning but can be "too creative" — `container orchestration` might match `Kubernetes` semantically, which is usually fine. But for hard requirements like "must have Kubernetes certification" or a specific visa type, you need exact keyword matching. Hybrid = semantic + BM25 gives the best of both.

## Why async processing (Celery + Redis)?
CV parsing + embedding takes 1–3 seconds. If done synchronously during upload, users wait. Async means the upload returns instantly, the pipeline runs in the background, and the UI updates when results are ready.

## Why exponential decay for recency scoring?
A candidate active yesterday is much more valuable than one active 2 weeks ago, but the difference between 30 days and 45 days is marginal. Exponential decay (half-life ~10 days) captures this non-linear relationship naturally.

## Why the anonymised preview feature?
Reduces employer risk before spending credits. Showing match score, skills, and location (but not name/contact) gives enough signal to justify the purchase. This directly increases credit conversion rates.
