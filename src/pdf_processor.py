"""
pdf_processor.py - Step 1 of the RAG pipeline: get text out of a PDF.

What this module does (in plain words):
    1. Receives the raw bytes of an uploaded PDF file.
    2. Opens it with PyMuPDF (imported as ``pymupdf``).
    3. Reads the text of every page and remembers the page number.
    4. Raises a friendly ``PDFProcessingError`` for bad input
       (empty file, not a PDF, password protected, or no text at all).

Why page numbers matter: later we show the user *where* an answer came from
("handbook.pdf, page 3"), so we must keep the page number attached to the text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import pymupdf


class PDFProcessingError(Exception):
    """Raised when a PDF cannot be read or contains no usable text."""


@dataclass
class PageText:
    """Text of a single PDF page. ``page_number`` starts at 1 (like a human reader)."""

    page_number: int
    text: str


@dataclass
class Document:
    """A processed PDF: its name, total page count and the pages that contain text."""

    name: str
    num_pages: int
    pages: list[PageText] = field(default_factory=list)

    @property
    def total_chars(self) -> int:
        return sum(len(p.text) for p in self.pages)

    @property
    def word_count(self) -> int:
        return sum(len(p.text.split()) for p in self.pages)

    @property
    def empty_pages(self) -> int:
        """Pages without extractable text (e.g. images or blank pages)."""
        return self.num_pages - len(self.pages)


def clean_text(text: str) -> str:
    """Tidy up raw PDF text without changing its meaning.

    - removes NULL characters that some PDFs contain
    - joins words split by a hyphen at the end of a line ("informa-\\ntion")
    - collapses runs of spaces/tabs and of blank lines
    """
    text = text.replace("\x00", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_text_from_pdf(file_bytes: bytes, name: str = "document.pdf") -> Document:
    """Extract page-by-page text from PDF bytes.

    Args:
        file_bytes: the raw content of the PDF file.
        name: the file name, stored so we can cite it later.

    Returns:
        A ``Document`` with one ``PageText`` per page that has text.

    Raises:
        PDFProcessingError: if the file is empty, invalid, encrypted or has no text.
    """
    if not file_bytes:
        raise PDFProcessingError(f"'{name}' is empty (0 bytes).")

    try:
        pdf = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:  # PyMuPDF raises different error types for broken files
        raise PDFProcessingError(f"'{name}' is not a valid PDF file.") from exc

    with pdf:
        if pdf.needs_pass:
            raise PDFProcessingError(f"'{name}' is password protected. Please upload an unlocked PDF.")
        if pdf.page_count == 0:
            raise PDFProcessingError(f"'{name}' has no pages.")

        pages: list[PageText] = []
        for index, page in enumerate(pdf):
            text = clean_text(page.get_text("text"))
            if text:
                pages.append(PageText(page_number=index + 1, text=text))

        document = Document(name=name, num_pages=pdf.page_count, pages=pages)

    if not document.pages:
        raise PDFProcessingError(
            f"No text could be extracted from '{name}'. It may be a scanned/image-only PDF "
            "(this app does not perform OCR)."
        )
    return document
