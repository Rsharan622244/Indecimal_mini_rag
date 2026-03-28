"""
retriever.py
------------
Builds and queries a FAISS vector index for semantic similarity search.

How it works:
  1. All chunk embeddings are added to a FAISS IndexFlatIP (inner-product).
     Because embeddings are L2-normalised, inner-product == cosine similarity.
  2. At query time the question is embedded, and the top-K most similar
     chunk embeddings are returned.
  3. The index is persisted to disk so it only needs to be built once.
"""

import os
import json
import numpy as np
import faiss
from typing import List, Dict, Tuple
from pathlib import Path


# ── Constants ─────────────────────────────────────────────────────────────────
DEFAULT_INDEX_DIR  = "vector_store"
FAISS_INDEX_FILE   = "faiss_index.bin"
CHUNKS_META_FILE   = "chunks_metadata.json"
TOP_K_DEFAULT      = 3


# ── Build / Save ──────────────────────────────────────────────────────────────

def build_index(
    embeddings: np.ndarray,
    chunks: List[Dict[str, str]],
    index_dir: str = DEFAULT_INDEX_DIR
) -> faiss.Index:
    """
    Build a FAISS index from chunk embeddings and persist it to disk.

    Args:
        embeddings: Float32 numpy array of shape (N, dim).
        chunks:     Parallel list of chunk metadata dicts.
        index_dir:  Directory to save the index and metadata.

    Returns:
        The built faiss.Index object.
    """
    Path(index_dir).mkdir(parents=True, exist_ok=True)

    # Ensure float32
    embeddings = embeddings.astype(np.float32)
    dim = embeddings.shape[1]

    # IndexFlatIP: exact inner-product search (cosine with normalised vectors)
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    # Persist index
    index_path = os.path.join(index_dir, FAISS_INDEX_FILE)
    faiss.write_index(index, index_path)
    print(f"  ✅ FAISS index saved → {index_path}  ({index.ntotal} vectors)")

    # Persist chunk metadata (text + source filename)
    meta_path = os.path.join(index_dir, CHUNKS_META_FILE)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    print(f"  ✅ Chunk metadata saved → {meta_path}")

    return index


# ── Load ──────────────────────────────────────────────────────────────────────

def load_index(
    index_dir: str = DEFAULT_INDEX_DIR
) -> Tuple[faiss.Index, List[Dict[str, str]]]:
    """
    Load a previously saved FAISS index and chunk metadata from disk.

    Args:
        index_dir: Directory containing the saved files.

    Returns:
        Tuple of (faiss.Index, list-of-chunk-dicts).
    """
    index_path = os.path.join(index_dir, FAISS_INDEX_FILE)
    meta_path  = os.path.join(index_dir, CHUNKS_META_FILE)

    if not os.path.exists(index_path):
        raise FileNotFoundError(
            f"FAISS index not found at '{index_path}'. "
            "Run the ingestion pipeline first."
        )

    index = faiss.read_index(index_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    print(f"✅ FAISS index loaded ({index.ntotal} vectors, dim={index.d})")
    return index, chunks


def index_exists(index_dir: str = DEFAULT_INDEX_DIR) -> bool:
    """Return True if a saved index is present on disk."""
    return os.path.exists(os.path.join(index_dir, FAISS_INDEX_FILE))


# ── Retrieve ──────────────────────────────────────────────────────────────────

def retrieve(
    query_embedding: np.ndarray,
    index: faiss.Index,
    chunks: List[Dict[str, str]],
    top_k: int = TOP_K_DEFAULT
) -> List[Dict[str, str]]:
    """
    Retrieve the top-K most relevant chunks for a query embedding.

    Args:
        query_embedding: Shape (1, dim) float32 array.
        index:           Loaded FAISS index.
        chunks:          Parallel metadata list.
        top_k:           Number of chunks to return.

    Returns:
        List of up to top_k chunk dicts, each augmented with a 'score' key.
    """
    query_embedding = query_embedding.astype(np.float32)
    scores, indices = index.search(query_embedding, top_k)

    results = []
    for rank, (idx, score) in enumerate(zip(indices[0], scores[0])):
        if idx == -1:          # FAISS returns -1 when fewer than top_k exist
            continue
        chunk = dict(chunks[idx])   # copy so we don't mutate the original
        chunk["score"] = float(score)
        chunk["rank"]  = rank + 1
        results.append(chunk)

    return results


if __name__ == "__main__":
    # Quick smoke-test (requires a built index)
    if index_exists():
        from src.embedder import embed_query
        idx, meta = load_index()
        q_emb = embed_query("What causes construction delays?")
        hits  = retrieve(q_emb, idx, meta, top_k=3)
        for h in hits:
            print(f"[{h['rank']}] score={h['score']:.4f}  {h['text'][:80]}…")
    else:
        print("No index found. Run the ingestion pipeline first.")
