"""
embeddings.py - Step 3 of the RAG pipeline: turn text into vectors.

An "embedding" is a list of numbers (here 384 of them) that represents the
MEANING of a text. Sentences that mean similar things get vectors that point
in similar directions, even when they use different words
("car" vs "automobile"). That is what lets us search by meaning.

We use the free, open-source Sentence Transformers model
``all-MiniLM-L6-v2``: it is small (~90 MB), fast on a CPU and good enough for
document search. It runs locally - no API key or cost.

All vectors are L2-normalised (length 1). For normalised vectors the dot
product equals the cosine similarity, which is what our FAISS index uses.
"""

from __future__ import annotations

import numpy as np

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder:
    """Small wrapper around a Sentence Transformers model."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL, model=None):
        """
        Args:
            model_name: Hugging Face model id to download/load.
            model: an already-created model object (used by tests to inject a fake).
        """
        if model is None:
            # Imported here so the (slow) import only happens when really needed.
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(model_name)
        self.model = model
        self.model_name = model_name
        get_dim = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
        self.dimension: int = int(get_dim())

    def embed(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Embed many texts. Returns a float32 array of shape (len(texts), dimension)."""
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        vectors = self.model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a single question. Returns shape (1, dimension)."""
        return self.embed([text])
