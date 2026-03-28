"""
document_loader.py
------------------
Loads documents from the /data directory and extracts raw text.

Supported formats:
  - .md   (Markdown)  — read directly as plain text
  - .pdf  (PDF)       — parsed with pypdf (kept for flexibility)
  - .txt  (Plain text)— read directly
"""

import os
import re
from pathlib import Path
from typing import List, Dict


def load_documents(data_dir: str = "data") -> List[Dict[str, str]]:
    """
    Load all .md, .txt, and .pdf files from the specified directory.

    Args:
        data_dir: Path to the directory containing documents.

    Returns:
        List of dicts with keys: 'filename', 'text'
    """
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory '{data_dir}' not found.")

    # Supported extensions in priority order
    supported = [".md", ".txt", ".pdf"]
    all_files = [
        f for f in data_path.iterdir()
        if f.suffix.lower() in supported
    ]

    if not all_files:
        raise ValueError(
            f"No supported files (.md, .txt, .pdf) found in '{data_dir}'."
        )

    documents = []
    for file in sorted(all_files):
        print(f"  Loading: {file.name}")
        ext = file.suffix.lower()

        if ext in (".md", ".txt"):
            text = load_text_file(str(file))
        elif ext == ".pdf":
            text = load_pdf_file(str(file))
        else:
            continue

        if text.strip():
            documents.append({
                "filename": file.name,
                "text": text
            })
        else:
            print(f"  Warning: No text extracted from {file.name}")

    print(f"\n✅ Loaded {len(documents)} document(s) from '{data_dir}'")
    return documents


# ── Format-specific loaders ───────────────────────────────────────────────────

def load_text_file(path: str) -> str:
    """Read a .md or .txt file and return clean plain text."""
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    return clean_markdown(raw)


def clean_markdown(text: str) -> str:
    """
    Strip common Markdown syntax so the embedder sees clean prose.

    Removes:
      - Heading markers  (# ## ###)
      - Bold / italic    (**text**, *text*, __text__, _text_)
      - Inline code      (`code`)
      - Code blocks      (``` ... ```)
      - Links            [label](url)  →  label
      - Images           ![alt](url)   →  (removed)
      - Horizontal rules (--- or ***)
      - HTML tags        (<br>, <div> …)
    Keeps:
      - All actual prose / sentence content
      - Bullet/numbered list text (removes only the marker)
    """
    # Remove fenced code blocks entirely
    text = re.sub(r"```[\s\S]*?```", "", text)

    # Remove inline code
    text = re.sub(r"`[^`]*`", "", text)

    # Convert links to just their label text
    text = re.sub(r"!\[.*?\]\(.*?\)", "", text)            # images → remove
    text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)  # links → label

    # Remove heading markers
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)

    # Remove bold / italic markers
    text = re.sub(r"\*{1,3}([^*]+)\*{1,3}", r"\1", text)
    text = re.sub(r"_{1,3}([^_]+)_{1,3}", r"\1", text)

    # Remove horizontal rules
    text = re.sub(r"^[-*_]{3,}\s*$", "", text, flags=re.MULTILINE)

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", "", text)

    # Remove list markers (-, *, 1.) but keep the text
    text = re.sub(r"^\s*[-*+]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*\d+\.\s+", "", text, flags=re.MULTILINE)

    # Collapse multiple blank lines into one
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def load_pdf_file(path: str) -> str:
    """Extract text from a PDF file using pypdf."""
    try:
        from pypdf import PdfReader
    except ImportError:
        try:
            from PyPDF2 import PdfReader
        except ImportError:
            raise ImportError(
                "pypdf is required for PDF support. "
                "Run: pip install pypdf"
            )

    reader = PdfReader(path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


# ── CLI test ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    docs = load_documents("data")
    for doc in docs:
        print(f"\n--- {doc['filename']} ---")
        print(doc["text"][:500])
        print("...")