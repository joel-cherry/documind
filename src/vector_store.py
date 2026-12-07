"""
vector_store.py - Step 4 of the RAG pipeline: store vectors and search them.

FAISS (Facebook AI Similarity Search) is a library for fast nearest-neighbour
search over vectors. We use the simplest index, ``IndexFlatIP``:
    - "Flat"  = it compares the question against EVERY stored vector (exact search;
                perfectly fine for thousands of chunks).
    - "IP"    = Inner Product. Because our vectors are normalised, the inner
                product is the cosine similarity (1.0 = same meaning, 0 = unrelated).

FAISS only stores numbers, so we keep a parallel Python list of ``Chunk``
objects: vector #i in the index belongs to ``self.chunks[i]``.
"""

from __future__ import annotations

from dataclasses import dataclass

import faiss
import numpy as np

from src.text_chunker import Chunk


@dataclass
class SearchResult:
    chunk: Chunk
    score: float  # cosine similarity, higher = more relevant
    rank: int  # 1 = best match


class VectorStore:
    """An in-memory FAISS index plus the chunks it describes."""

    def __init__(self, dimension: int):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.chunks: list[Chunk] = []
        self._vectors = np.zeros((0, dimension), dtype=np.float32)  # kept to allow removal

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def document_names(self) -> list[str]:
        return sorted({c.doc_name for c in self.chunks})

    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        """Add chunks and their embeddings (one row per chunk)."""
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        if embeddings.ndim != 2 or embeddings.shape[1] != self.dimension:
            raise ValueError(f"Expected embeddings of shape (n, {self.dimension}), got {embeddings.shape}.")
        if len(chunks) != embeddings.shape[0]:
            raise ValueError("Number of chunks and number of embeddings must match.")
        if not chunks:
            return
        self.index.add(embeddings)
        self.chunks.extend(chunks)
        self._vectors = np.vstack([self._vectors, embeddings])

    def search(self, query_embedding: np.ndarray, k: int = 4) -> list[SearchResult]:
        """Return the ``k`` chunks most similar to the query vector."""
        if len(self) == 0 or k <= 0:
            return []
        query = np.ascontiguousarray(query_embedding, dtype=np.float32).reshape(1, -1)
        k = min(k, len(self))
        scores, indices = self.index.search(query, k)
        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if idx == -1:  # FAISS uses -1 for "no result"
                continue
            results.append(SearchResult(chunk=self.chunks[idx], score=float(score), rank=rank))
        return results

    def remove_document(self, doc_name: str) -> int:
        """Remove all chunks of one document by rebuilding the index. Returns removed count."""
        keep = [i for i, c in enumerate(self.chunks) if c.doc_name != doc_name]
        removed = len(self.chunks) - len(keep)
        if removed:
            kept_chunks = [self.chunks[i] for i in keep]
            kept_vectors = self._vectors[keep] if keep else np.zeros((0, self.dimension), dtype=np.float32)
            self.clear()
            self.add(kept_chunks, kept_vectors)
        return removed

    def clear(self) -> None:
        self.index.reset()
        self.chunks = []
        self._vectors = np.zeros((0, self.dimension), dtype=np.float32)
