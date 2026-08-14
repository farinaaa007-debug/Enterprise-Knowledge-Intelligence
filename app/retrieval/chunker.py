import re


def chunk_text(text, chunk_size=800, overlap=120):
    """Split document text into overlapping chunks."""
    text = re.sub(r"\s+", " ", text or "").strip()

    if not text:
        return []

    if overlap >= chunk_size:
        overlap = chunk_size // 4

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - overlap

    return chunks
