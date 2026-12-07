"""Shared test helpers (pytest loads this file automatically)."""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pymupdf
import pytest

# Make "import src.xxx" work when running `pytest` from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def make_pdf_bytes(pages: list[str]) -> bytes:
    """Create a PDF in memory. Each string becomes one page ("" = blank page)."""
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


class FakeEmbedder:
    """A tiny, deterministic stand-in for the Sentence Transformers model.

    It turns text into a "bag of words" vector using hashing, so texts that share
    words get similar vectors. Good enough to test retrieval logic without
    downloading a 90 MB model.
    """

    dimension = 1024  # many buckets so unrelated words rarely collide

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimension
                vectors[row, bucket] += 1.0
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed([text])


class FakeLLM:
    """Records prompts and returns a canned reply instead of calling Gemini."""

    def __init__(self, reply: str = "The answer is 42. [Source 1]"):
        self.reply = reply
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.reply


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()
