"""
chatbot.py  —  Streamlit web interface for the Mini RAG Construction Assistant
------------------------------------------------------------------------------
Run with:
    streamlit run app/chatbot.py
"""

import os
import sys
from dotenv import load_dotenv

# Load .env from the project root (one level up from app/)
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
from src.rag_pipeline import RAGPipeline


# ── Page configuration ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Construction Marketplace Assistant",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Theme-aware CSS ────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2rem;
        font-weight: 700;
        color: inherit;
        margin-bottom: 0.25rem;
    }
    .sub-header {
        font-size: 1rem;
        color: inherit;
        opacity: 0.7;
        margin-bottom: 1.5rem;
    }
    .chunk-box {
        background-color: rgba(74, 108, 247, 0.12);
        border-left: 4px solid #4a6cf7;
        padding: 0.75rem 1rem;
        border-radius: 0.5rem;
        margin-bottom: 0.75rem;
        font-size: 0.9rem;
        color: inherit;
    }
    .chunk-box strong { color: inherit; }
    .chunk-box em { color: inherit; opacity: 0.75; }
    .answer-box {
        background-color: rgba(67, 160, 71, 0.12);
        border-left: 4px solid #43a047;
        padding: 1rem;
        border-radius: 0.5rem;
        font-size: 1rem;
        color: inherit;
    }
</style>
""", unsafe_allow_html=True)


# ── API key — from environment only, never shown in UI ─────────────────────────
# Locally:  set in .env file
# Deployed: set in Streamlit Cloud Secrets / HuggingFace Secrets
api_key = os.getenv("OPENROUTER_API_KEY", "")


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("assets/logo.svg", width=264)
    st.title("⚙️ Configuration")

    # Show connection status instead of the key itself
    if api_key:
        st.success("🔑 API key loaded", icon="✅")
    else:
        st.error("⚠️ API key missing. Set OPENROUTER_API_KEY in environment.", icon="🚨")

    top_k = st.slider(
        "Top-K Chunks to Retrieve",
        min_value=1, max_value=6, value=3,
        help="Number of document chunks used to form the answer."
    )

    st.divider()
    st.markdown("**Model:** `meta-llama/llama-3.3-70b-instruct:free`")
    st.markdown("**Embeddings:** `all-MiniLM-L6-v2`")
    st.markdown("**Vector DB:** FAISS IndexFlatIP")

    st.divider()

    force_reingest = st.button("🔄 Re-ingest Documents")
    if force_reingest:
        if "pipeline" in st.session_state:
            del st.session_state["pipeline"]
        st.success("Index cleared. Will rebuild on next query.")

    st.divider()
    st.caption("iNDECIMAL · Mini RAG Assignment")


# ── Pipeline initialisation (cached per session) ───────────────────────────────
@st.cache_resource(show_spinner="⚙️ Building vector index from documents …")
def get_pipeline(k: int) -> RAGPipeline:
    return RAGPipeline(
        data_dir  = "data",
        index_dir = "vector_store",
        top_k     = k,
        api_key   = api_key,     # read from env, never from UI input
    )


# ── Main UI ────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-header">🏗️ Construction Marketplace Assistant</div>',
            unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Ask questions about Indecimal\'s packages, '
    'policies, and construction process.</div>',
    unsafe_allow_html=True
)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "chunks" in msg:
            with st.expander("📚 Retrieved Context", expanded=False):
                for chunk in msg["chunks"]:
                    st.markdown(
                        f'<div class="chunk-box">'
                        f'<strong>Chunk {chunk["rank"]}</strong> '
                        f'<em>(source: {chunk.get("filename","?")}, '
                        f'similarity: {chunk.get("score", 0):.3f})</em><br><br>'
                        f'{chunk["text"]}'
                        f'</div>',
                        unsafe_allow_html=True
                    )

if prompt := st.chat_input("Ask a question about Indecimal …"):

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("🔍 Searching documents and generating answer …"):
            try:
                pipeline = get_pipeline(top_k)
                result   = pipeline.query(prompt)
            except Exception as e:
                st.error(f"Pipeline error: {e}")
                st.stop()

        with st.expander("📚 Retrieved Context", expanded=True):
            if result["retrieved_chunks"]:
                for chunk in result["retrieved_chunks"]:
                    st.markdown(
                        f'<div class="chunk-box">'
                        f'<strong>Chunk {chunk["rank"]}</strong> '
                        f'<em>(source: {chunk.get("filename","?")}, '
                        f'similarity: {chunk.get("score", 0):.3f})</em><br><br>'
                        f'{chunk["text"]}'
                        f'</div>',
                        unsafe_allow_html=True
                    )
            else:
                st.info("No relevant chunks found.")

        st.markdown("**💬 Final Answer:**")
        st.markdown(
            f'<div class="answer-box">{result["answer"]}</div>',
            unsafe_allow_html=True
        )

        st.session_state.messages.append({
            "role":    "assistant",
            "content": result["answer"],
            "chunks":  result["retrieved_chunks"],
        })

if not st.session_state.messages:
    st.info(
        "💡 **Example questions to try:**\n\n"
        "- What packages does Indecimal offer?\n"
        "- What is the price of the Premier package?\n"
        "- How does the escrow payment system work?\n"
        "- What does the maintenance program cover?\n"
        "- How many quality checkpoints does Indecimal have?"
    )