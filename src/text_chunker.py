"""
text_chunker.py
---------------
Splits large document texts into smaller overlapping chunks
for improved semantic retrieval.

Strategy:
  - chunk_size  = 500 characters
  - overlap     = 100 characters

Overlap ensures context is preserved across chunk boundaries,
so a sentence split across two chunks still appears complete
in at least one of them.
"""

from typing import List, Dict


def chunk_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 100
) -> List[str]:
    """
    Split a text string into overlapping chunks.

    Args:
        text:       The input text to chunk.
        chunk_size: Maximum number of characters per chunk.
        overlap:    Number of overlapping characters between consecutive chunks.

    Returns:
        List of text chunk strings.
    """
    if not text.strip():
        return []

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size

        # Try to break at a sentence or word boundary for cleaner chunks
        if end < text_length:
            # Look for the last sentence-ending punctuation within the chunk
            break_point = _find_break_point(text, start, end)
            if break_point > start:
                end = break_point

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        # Move forward by (chunk_size - overlap)
        start += chunk_size - overlap

    return chunks


def _find_break_point(text: str, start: int, end: int) -> int:
    """
    Find a natural break point (sentence or word boundary)
    near the end of the chunk window.

    Looks backward from 'end' for '. ', '? ', '! ', or ' '.
    Falls back to 'end' if no good break found.
    """
    # Look for sentence-ending punctuation in last 20% of chunk
    search_start = end - max(1, (end - start) // 5)

    for i in range(end, search_start, -1):
        if i < len(text) and text[i - 1] in ".?!" and text[i] == " ":
            return i

    # Fall back to last whitespace
    for i in range(end, search_start, -1):
        if i < len(text) and text[i] == " ":
            return i

    return end


def chunk_documents(
    documents: List[Dict[str, str]],
    chunk_size: int = 500,
    overlap: int = 100
) -> List[Dict[str, str]]:
    """
    Chunk all documents in the loaded document list.

    Args:
        documents:  List of dicts with 'filename' and 'text' keys.
        chunk_size: Max characters per chunk.
        overlap:    Overlap characters between consecutive chunks.

    Returns:
        List of dicts with keys: 'chunk_id', 'filename', 'text'
    """
    all_chunks = []
    chunk_id = 0

    for doc in documents:
        doc_chunks = chunk_text(doc["text"], chunk_size, overlap)
        for chunk in doc_chunks:
            all_chunks.append({
                "chunk_id": chunk_id,
                "filename": doc["filename"],
                "text": chunk
            })
            chunk_id += 1

    print(f"✅ Created {len(all_chunks)} chunks from {len(documents)} document(s)")
    return all_chunks


if __name__ == "__main__":
    # Quick sanity check
    sample = (
        "Weather conditions may significantly delay construction projects. "
        "Heavy rain, storms, or extreme temperatures can slow progress. "
        "Supply chain disruptions may affect material availability. "
        "Labor shortages can slow project completion significantly."
    ) * 10  # repeat to get a longer text

    chunks = chunk_text(sample)
    print(f"Chunks produced: {len(chunks)}")
    for i, c in enumerate(chunks[:3]):
        print(f"\n--- Chunk {i} ({len(c)} chars) ---\n{c}")
