"""
embedder.py
-----------
Converts text chunks into dense vector embeddings using
sentence-transformers/all-MiniLM-L6-v2.

Why this model?
  - Lightweight (~80 MB) — fast to load and run on CPU
  - 384-dimensional embeddings — compact but expressive
  - Excellent semantic similarity performance on short passages
  - Widely used benchmark model for RAG pipelines
"""

import numpy as np
from typing import List, Dict
from sentence_transformers import SentenceTransformer


# ── Singleton model (loaded once, reused) ────────────────────────────────────
_MODEL: SentenceTransformer | None = None
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def get_model() -> SentenceTransformer:
    """Return the embedding model, loading it on first call."""
    global _MODEL
    if _MODEL is None:
        print(f"  Loading embedding model: {MODEL_NAME}")
        _MODEL = SentenceTransformer(MODEL_NAME)
        print(f"  ✅ Model loaded (embedding dim: {_MODEL.get_sentence_embedding_dimension()})")
    return _MODEL


# ── Public API ────────────────────────────────────────────────────────────────

def embed_texts(texts: List[str], batch_size: int = 64) -> np.ndarray:
    """
    Embed a list of text strings.

    Args:
        texts:      List of strings to embed.
        batch_size: Number of texts processed per batch (memory control).

    Returns:
        NumPy array of shape (len(texts), embedding_dim).
    """
    model = get_model()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=len(texts) > 20,
        convert_to_numpy=True,
        normalize_embeddings=True   # L2-normalised → cosine ≡ dot-product
    )
    return embeddings


def embed_chunks(chunks: List[Dict[str, str]]) -> np.ndarray:
    """
    Embed all chunks extracted from documents.

    Args:
        chunks: List of chunk dicts (must have a 'text' key).

    Returns:
        NumPy array of shape (num_chunks, embedding_dim).
    """
    texts = [c["text"] for c in chunks]
    print(f"  Embedding {len(texts)} chunks …")
    embeddings = embed_texts(texts)
    print(f"  ✅ Embeddings shape: {embeddings.shape}")
    return embeddings


def embed_query(query: str) -> np.ndarray:
    """
    Embed a single user query string.

    Args:
        query: User question.

    Returns:
        NumPy array of shape (1, embedding_dim).
    """
    return embed_texts([query])


if __name__ == "__main__":
    samples = [
        "Weather conditions may delay construction projects.",
        "Supply chain disruptions affect material availability.",
        "Labor shortages slow project progress.",
    ]
    embs = embed_texts(samples)
    print(f"Shape: {embs.shape}")
    print(f"First vector (first 5 dims): {embs[0][:5]}")
