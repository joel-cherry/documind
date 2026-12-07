"""
text_chunker.py - Step 2 of the RAG pipeline: split text into small pieces.

Why chunk at all?
    An embedding model turns a piece of text into ONE vector. A whole 30-page
    document squeezed into one vector loses detail, and we cannot send an entire
    book to the LLM for every question. So we cut the text into "chunks" of a
    few hundred characters and later retrieve only the most relevant ones.

Why overlap?
    If a sentence is cut in half at a chunk border, the overlap makes sure the
    full sentence still appears in at least one chunk.

Design decision: we chunk each PAGE separately, so every chunk belongs to
exactly one page and we can cite "page 4" with confidence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.pdf_processor import Document

DEFAULT_CHUNK_SIZE = 800  # characters
DEFAULT_CHUNK_OVERLAP = 150  # characters


@dataclass
class Chunk:
    """A piece of text plus the metadata we need to cite it."""

    text: str
    doc_name: str
    page_number: int
    chunk_id: str


def _validate(chunk_size: int, overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive number.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size.")


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split ``text`` into chunks of at most ``chunk_size`` characters.

    The splitter prefers to cut at a space so words are not broken in half.
    Consecutive chunks share roughly ``overlap`` characters.
    """
    _validate(chunk_size, overlap)
    text = re.sub(r"\s+", " ", text).strip()  # one line of text, single spaces
    if not text:
        return []

    chunks: list[str] = []
    start = 0
    length = len(text)

    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            # Cut at the last space in the second half of the window (if any).
            space = text.rfind(" ", start + chunk_size // 2, end)
            if space != -1:
                end = space

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= length:
            break

        # Step back by `overlap` characters, then move forward to a word start.
        next_start = max(end - overlap, start + 1)
        space = text.find(" ", next_start, end)
        if space != -1 and overlap > 0:
            next_start = space + 1
        elif overlap == 0:
            next_start = end
        start = next_start

    return chunks


def chunk_document(
    document: Document,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
    """Chunk every page of a ``Document`` and attach document name + page number."""
    chunks: list[Chunk] = []
    for page in document.pages:
        for index, piece in enumerate(chunk_text(page.text, chunk_size, overlap)):
            chunks.append(
                Chunk(
                    text=piece,
                    doc_name=document.name,
                    page_number=page.page_number,
                    chunk_id=f"{document.name}::p{page.page_number}::c{index}",
                )
            )
    return chunks
