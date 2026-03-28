# 🏗️ Mini RAG Construction Assistant

A **Retrieval-Augmented Generation (RAG)** chatbot that answers questions strictly from a small set of internal construction-domain documents — no hallucinations, full transparency.

---

## 📐 Architecture Overview

```
Documents (PDF)
      ↓
Text Extraction   [pypdf]
      ↓
Chunking          [500 chars, 100 overlap]
      ↓
Embeddings        [all-MiniLM-L6-v2]
      ↓
FAISS Index       [IndexFlatIP — cosine similarity]
      ↓
User Query
      ↓
Semantic Retrieval [Top-3 chunks]
      ↓
LLM Prompt        [context-grounded]
      ↓
Generated Answer  [mistral-7b-instruct via OpenRouter]
```

---

## 🔢 Embedding Model

**Model:** `sentence-transformers/all-MiniLM-L6-v2`

**Why this model?**
- **Lightweight (~80 MB):** Downloads quickly and runs on CPU without a GPU.
- **Fast inference:** Encodes hundreds of chunks in seconds, keeping startup time short.
- **384-dimensional vectors:** Compact enough for a local FAISS index, yet expressive enough to capture nuanced semantics.
- **Strong semantic similarity:** Consistently ranks in the top tier of MTEB (Massive Text Embedding Benchmark) for sentence similarity tasks.
- **L2-normalised output:** When vectors are normalised, inner-product search equals cosine similarity, which is what FAISS `IndexFlatIP` computes — a clean and efficient setup.

---

## ✂️ Chunking Strategy

| Parameter    | Value           |
|--------------|-----------------|
| `chunk_size` | **500 characters** |
| `overlap`    | **100 characters** |

**Why 500 / 100?**

- **500 characters** (~80–100 words) is large enough to contain a complete idea or policy clause, but small enough that the retrieved chunk remains focused and doesn't dilute the LLM's context with irrelevant text.
- **100-character overlap** (~15–20 words) ensures that a sentence or phrase split across two adjacent chunks still appears fully in at least one of them. Without overlap, concepts at chunk boundaries would be lost.
- A natural-language break-point finder (`_find_break_point`) tries to end each chunk at a sentence boundary (`.`, `?`, `!`) before falling back to a word boundary — producing cleaner, more readable chunks.

---

## 🗄️ Retrieval Method

**Database:** FAISS (Facebook AI Similarity Search) — `IndexFlatIP`

**How it works:**

1. During ingestion, every chunk embedding is added to a FAISS `IndexFlatIP` (inner-product index).
2. Because all embeddings are **L2-normalised**, inner-product ≡ cosine similarity.
3. At query time, the question is embedded with the same model, and FAISS performs an **exact** nearest-neighbour search across all stored vectors in milliseconds.
4. The **top-K = 3** chunks with the highest cosine similarity scores are returned.

**Why FAISS?**
- Zero external service dependencies — the entire index lives in a local `.bin` file.
- Exact search (no approximation error) on a small corpus.
- Extremely fast: a corpus of thousands of chunks is searched in < 10 ms.

---

## 🔒 Grounding Method

The LLM is instructed to answer **strictly from retrieved context** via a two-part prompt:

**System message:**
> "You are a helpful assistant for a construction marketplace. Answer questions strictly based on the provided context. Do NOT use any outside knowledge. If the answer is not in the context, respond with: 'I'm sorry, that information is not available in the provided documents.'"

**User message:**
```
Context:
[Chunk 1 | Source: doc1.pdf]
<text of chunk>

[Chunk 2 | Source: doc1.pdf]
<text of chunk>

[Chunk 3 | Source: doc2.pdf]
<text of chunk>

Question:
<user's question>

Answer (based ONLY on the context above):
```

**Additional measures against hallucination:**
- `temperature = 0.2` — low temperature means more deterministic, less "creative" outputs.
- Context includes source filenames so the LLM can attribute answers.
- The UI always **displays the retrieved chunks** alongside the answer, so the user can verify the source of every claim.

---

## 📁 Project Structure

```
mini-rag-assistant/
│
├── data/                        ← Place your PDF documents here
│   └── (construction PDFs)
│
├── vector_store/                ← Auto-created; stores the FAISS index
│   ├── faiss_index.bin
│   └── chunks_metadata.json
│
├── src/
│   ├── __init__.py
│   ├── document_loader.py       ← PDF loading & text extraction (pypdf)
│   ├── text_chunker.py          ← Character-level chunking with overlap
│   ├── embedder.py              ← Sentence-transformer embeddings
│   ├── retriever.py             ← FAISS index build, save, load, search
│   ├── generator.py             ← OpenRouter LLM call + prompt template
│   └── rag_pipeline.py          ← Orchestrates ingestion + query flow
│
├── app/
│   └── chatbot.py               ← Streamlit web interface
│
├── requirements.txt
└── README.md
```

---

## 🚀 Running Instructions

### 1. Clone / download the project

```bash
git clone <repo-url>
cd mini-rag-assistant
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
# macOS / Linux
source venv/bin/activate
# Windows
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add your PDF documents

Copy your construction-domain PDF files into the `data/` directory:

```
data/
  construction_policies.pdf
  project_guidelines.pdf
  contractor_responsibilities.pdf
```

### 5. Set your OpenRouter API key

**Option A — environment variable (recommended):**
```bash
export OPENROUTER_API_KEY="sk-or-v1-your-key-here"
```

**Option B — `.env` file:**
```
OPENROUTER_API_KEY=sk-or-v1-your-key-here
```

Get a free API key at [https://openrouter.ai](https://openrouter.ai).

### 6. Launch the Streamlit app

```bash
streamlit run app/chatbot.py
```

The app will open at `http://localhost:8501`.

On first launch, the pipeline will:
- Extract text from all PDFs in `data/`
- Chunk the text
- Generate embeddings
- Build and save the FAISS index

Subsequent launches load the saved index instantly.

---

## 💬 Example Query

**Question:** What factors affect construction project delays?

**Retrieved Context:**

> **Chunk 1** _(source: construction_policies.pdf, similarity: 0.912)_
> Weather conditions may significantly delay construction projects. Heavy rain, storms, or extreme temperatures can slow progress.

> **Chunk 2** _(source: project_guidelines.pdf, similarity: 0.887)_
> Supply chain disruptions may affect material availability and lead to project delays.

> **Chunk 3** _(source: contractor_responsibilities.pdf, similarity: 0.843)_
> Labor shortages can slow project progress and affect overall timelines.

**Final Answer:**
> Construction project delays can occur due to weather conditions (such as heavy rain, storms, or extreme temperatures), supply chain disruptions that affect material availability, and labor shortages that slow overall progress.

---

## 🔧 Configuration Options

| Parameter    | Default                                  | Where to change          |
|--------------|------------------------------------------|--------------------------|
| `chunk_size` | 500                                      | `src/rag_pipeline.py`    |
| `overlap`    | 100                                      | `src/rag_pipeline.py`    |
| `top_k`      | 3 (adjustable in sidebar)                | Streamlit sidebar slider |
| LLM model    | `mistralai/mistral-7b-instruct`          | `src/generator.py`       |
| Embed model  | `sentence-transformers/all-MiniLM-L6-v2` | `src/embedder.py`        |

---

## 🌟 Optional Enhancements (Bonus)

- **Local LLM via Ollama:** Replace the OpenRouter call in `generator.py` with an Ollama endpoint (`http://localhost:11434/api/generate`) using `llama3` or `mistral`.
- **Retrieval quality analysis:** Log similarity scores and manually evaluate whether retrieved chunks are truly relevant.
- **Multi-query testing:** Use `src/rag_pipeline.py` as a CLI to batch-test multiple questions and compare outputs.
- **Pinecone / ChromaDB:** Swap out FAISS in `retriever.py` for a hosted vector database for scalability.
