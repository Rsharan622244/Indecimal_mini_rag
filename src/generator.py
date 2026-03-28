"""
generator.py
------------
Uses the OpenRouter API (free tier) to generate grounded answers
from retrieved document context.

NOTE: OpenRouter free models require the ':free' suffix in the model ID.
Default model: meta-llama/llama-3.3-70b-instruct:free
"""

import os
import requests
from typing import List, Dict

# ── Configuration ──────────────────────────────────────────────────────────────
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"

# Free models on OpenRouter require the :free suffix (as of 2025)
# Fallback list is tried in order if the primary model returns a 404
DEFAULT_MODEL = "meta-llama/llama-3.3-70b-instruct:free"
FALLBACK_MODELS = [
    "mistralai/mistral-7b-instruct:free",
    "google/gemma-3-4b-it:free",
    "openrouter/free",
]

MAX_TOKENS  = 512
TEMPERATURE = 0.2


# ── Prompt Template ────────────────────────────────────────────────────────────
SYSTEM_PROMPT = (
    "You are a helpful assistant for a construction marketplace called Indecimal. "
    "Your role is to answer questions strictly based on the provided context. "
    "Do NOT use any outside knowledge. "
    "If the answer is not in the context, respond with: "
    "'I'm sorry, that information is not available in the provided documents.'"
)

USER_PROMPT_TEMPLATE = """\
Context:
{context}

Question:
{question}

Answer (based ONLY on the context above):"""


# ── Internal API call ─────────────────────────────────────────────────────────

def _call_api(model: str, messages: list, api_key: str) -> requests.Response:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://mini-rag-construction.app",
        "X-Title": "Mini RAG Construction Assistant",
    }
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
    }
    return requests.post(
        OPENROUTER_API_URL,
        headers=headers,
        json=payload,
        timeout=60
    )


# ── Public API ────────────────────────────────────────────────────────────────

def generate_answer(
    question: str,
    retrieved_chunks: List[Dict[str, str]],
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
) -> str:
    """
    Generate a grounded answer using the OpenRouter LLM API.
    Automatically falls back to alternative free models on 404.
    """
    api_key = api_key or os.getenv("OPENROUTER_API_KEY", "")
    if not api_key:
        return (
            "⚠️  OpenRouter API key not found. "
            "Please set the OPENROUTER_API_KEY environment variable "
            "or paste it in the sidebar.\n\n"
            "Get a free key at https://openrouter.ai"
        )

    # Build context from retrieved chunks
    context_parts = []
    for i, chunk in enumerate(retrieved_chunks, start=1):
        source = chunk.get("filename", "unknown")
        context_parts.append(
            f"[Chunk {i} | Source: {source}]\n{chunk['text']}"
        )
    context = "\n\n".join(context_parts)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": USER_PROMPT_TEMPLATE.format(
            context=context, question=question
        )},
    ]

    # Try primary model, then fallbacks
    models_to_try = [model] + [m for m in FALLBACK_MODELS if m != model]

    for attempt_model in models_to_try:
        try:
            print(f"  Trying model: {attempt_model}")
            response = _call_api(attempt_model, messages, api_key)

            if response.status_code == 404:
                print(f"  404 — {attempt_model} not found, trying next...")
                continue

            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"].strip()

        except requests.exceptions.Timeout:
            return "⚠️  Request timed out. Please try again."
        except requests.exceptions.HTTPError as e:
            print(f"  HTTP error with {attempt_model}: {e}")
            continue
        except Exception as e:
            return f"⚠️  Unexpected error: {e}"

    return (
        "⚠️  All models returned 404. "
        "Please check https://openrouter.ai/models for currently available free models "
        "and update DEFAULT_MODEL in src/generator.py."
    )


def format_retrieved_chunks(chunks: List[Dict[str, str]]) -> str:
    """Format retrieved chunks for display in the Streamlit UI."""
    lines = []
    for chunk in chunks:
        rank   = chunk.get("rank", "?")
        source = chunk.get("filename", "unknown")
        score  = chunk.get("score", 0.0)
        text   = chunk.get("text", "")
        lines.append(
            f"**Chunk {rank}** _(source: {source}, similarity: {score:.3f})_\n\n"
            f"{text}"
        )
    return "\n\n---\n\n".join(lines)