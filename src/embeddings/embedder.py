"""
embedder.py
-----------
Converts text into semantic vector embeddings.
Uses sentence-transformers (free, runs locally).

In production: swap model for OpenAI text-embedding-3-small
or a fine-tuned domain-specific model for better accuracy.
"""

from typing import List
import hashlib
import json
import os


class Embedder:
    """
    Wraps a sentence-transformer model to produce text embeddings.

    Features:
    - In-memory cache to avoid re-embedding identical text
    - Easy swap between local model and OpenAI API
    - Returns normalized vectors (unit length) for cosine similarity
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", use_cache: bool = True):
        self.model_name = model_name
        self.use_cache = use_cache
        self._cache = {}
        self._model = None  # lazy load

    def _load_model(self):
        """Lazy-load the model only when first needed."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name)
                print(f"[Embedder] Loaded model: {self.model_name}")
            except ImportError:
                raise ImportError(
                    "sentence-transformers not installed. "
                    "Run: pip install sentence-transformers"
                )

    def _cache_key(self, text: str) -> str:
        return hashlib.md5(text.encode()).hexdigest()

    def embed(self, text: str) -> List[float]:
        """
        Embed a single string. Returns a list of floats (the vector).
        Results are cached in memory to save cost on repeated calls.
        """
        if self.use_cache:
            key = self._cache_key(text)
            if key in self._cache:
                return self._cache[key]

        self._load_model()
        vector = self._model.encode(text, normalize_embeddings=True).tolist()

        if self.use_cache:
            self._cache[key] = vector

        return vector

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Embed multiple texts at once (more efficient than calling embed() in a loop).
        Still applies per-item caching.
        """
        uncached, uncached_indices = [], []

        results = [None] * len(texts)

        for i, text in enumerate(texts):
            key = self._cache_key(text)
            if self.use_cache and key in self._cache:
                results[i] = self._cache[key]
            else:
                uncached.append(text)
                uncached_indices.append(i)

        if uncached:
            self._load_model()
            vectors = self._model.encode(uncached, normalize_embeddings=True).tolist()
            for idx, vec in zip(uncached_indices, vectors):
                results[idx] = vec
                if self.use_cache:
                    self._cache[self._cache_key(texts[idx])] = vec

        return results

    @property
    def cache_size(self) -> int:
        return len(self._cache)


# ── Quick test (runs without loading model) ──
if __name__ == "__main__":
    print("Embedder module loaded.")
    print("To test embedding, run:")
    print("  from src.embeddings.embedder import Embedder")
    print("  e = Embedder()")
    print("  vec = e.embed('Python developer with 5 years experience')")
    print("  print(len(vec))  # → 384 dimensions for MiniLM")
