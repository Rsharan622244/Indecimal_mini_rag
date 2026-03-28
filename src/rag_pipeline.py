"""
rag_pipeline.py
---------------
Orchestrates the full RAG pipeline:

  Ingestion (run once):
    PDF documents → text extraction → chunking
    → embedding → FAISS index saved to disk

  Query (run per question):
    user question → embedding → FAISS search
    → top-K chunks → LLM → grounded answer
"""

import os
from typing import List, Dict, Tuple

import faiss

from src.document_loader import load_documents
from src.text_chunker     import chunk_documents
from src.embedder         import embed_chunks, embed_query
from src.retriever        import build_index, load_index, index_exists, retrieve
from src.generator        import generate_answer, format_retrieved_chunks


# ── Default settings ───────────────────────────────────────────────────────────
DATA_DIR    = "data"
INDEX_DIR   = "vector_store"
TOP_K       = 3
CHUNK_SIZE  = 500
OVERLAP     = 100


# ── Ingestion pipeline ─────────────────────────────────────────────────────────

def ingest(
    data_dir:   str = DATA_DIR,
    index_dir:  str = INDEX_DIR,
    chunk_size: int = CHUNK_SIZE,
    overlap:    int = OVERLAP,
    force:      bool = False
) -> Tuple[faiss.Index, List[Dict]]:
    """
    Run the full ingestion pipeline.

    Steps:
      1. Load PDFs from data_dir
      2. Chunk the extracted text
      3. Embed all chunks
      4. Build & save FAISS index

    Args:
        data_dir:   Directory containing PDF files.
        index_dir:  Directory to save the FAISS index.
        chunk_size: Characters per chunk.
        overlap:    Overlap between chunks.
        force:      Re-ingest even if an index already exists.

    Returns:
        Tuple of (faiss.Index, chunks list).
    """
    if not force and index_exists(index_dir):
        print("📂 Existing index found. Loading from disk …")
        return load_index(index_dir)

    print("=" * 55)
    print("📄 STEP 1 — Loading documents")
    print("=" * 55)
    documents = load_documents(data_dir)

    print("\n" + "=" * 55)
    print("✂️  STEP 2 — Chunking text")
    print("=" * 55)
    chunks = chunk_documents(documents, chunk_size=chunk_size, overlap=overlap)

    print("\n" + "=" * 55)
    print("🔢 STEP 3 — Generating embeddings")
    print("=" * 55)
    embeddings = embed_chunks(chunks)

    print("\n" + "=" * 55)
    print("🗄️  STEP 4 — Building FAISS index")
    print("=" * 55)
    index = build_index(embeddings, chunks, index_dir=index_dir)

    print("\n✅ Ingestion complete!\n")
    return index, chunks


# ── Query pipeline ─────────────────────────────────────────────────────────────

class RAGPipeline:
    """
    Stateful pipeline object that holds the index in memory
    and exposes a query() method for the chatbot.
    """

    def __init__(
        self,
        data_dir:  str = DATA_DIR,
        index_dir: str = INDEX_DIR,
        top_k:     int = TOP_K,
        api_key:   str | None = None,
    ):
        self.top_k     = top_k
        self.api_key   = api_key or os.getenv("OPENROUTER_API_KEY", "")
        self.index_dir = index_dir
        self.data_dir  = data_dir

        # Load or build the index
        self.index, self.chunks = ingest(data_dir=data_dir, index_dir=index_dir)

    def query(self, question: str) -> Dict:
        """
        Answer a user question using the RAG pipeline.

        Args:
            question: The user's natural-language question.

        Returns:
            Dict with keys:
              - 'question':        original question
              - 'retrieved_chunks': list of top-K chunk dicts
              - 'answer':          LLM-generated answer string
              - 'formatted_chunks': markdown-ready chunk display string
        """
        if not question.strip():
            return {
                "question": question,
                "retrieved_chunks": [],
                "answer": "Please enter a question.",
                "formatted_chunks": "",
            }

        # 1. Embed the query
        q_emb = embed_query(question)

        # 2. Retrieve top-K chunks from FAISS
        retrieved = retrieve(q_emb, self.index, self.chunks, top_k=self.top_k)

        # 3. Generate answer via LLM
        answer = generate_answer(
            question=question,
            retrieved_chunks=retrieved,
            api_key=self.api_key,
        )

        return {
            "question":         question,
            "retrieved_chunks": retrieved,
            "answer":           answer,
            "formatted_chunks": format_retrieved_chunks(retrieved),
        }


# ── CLI entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    pipeline = RAGPipeline()

    test_questions = [
        "What factors affect construction project delays?",
        "What are contractor responsibilities on site?",
        "How are project timelines managed?",
    ]

    for q in test_questions:
        print("\n" + "=" * 60)
        print(f"❓  {q}")
        print("=" * 60)
        result = pipeline.query(q)

        print("\n📚 Retrieved Context:")
        for chunk in result["retrieved_chunks"]:
            print(f"\n  [{chunk['rank']}] (score={chunk['score']:.3f}) "
                  f"{chunk['text'][:120]}…")

        print(f"\n💬 Final Answer:\n{result['answer']}")
