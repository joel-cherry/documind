"""Tests for the Embedder wrapper.

Unit tests use a mocked model (fast, offline). One integration test loads the
real Sentence Transformers model; it is skipped automatically if the model
cannot be loaded (e.g. no internet on first run).
"""

import numpy as np
import pytest

from src.embeddings import Embedder


class MockSentenceModel:
    def get_sentence_embedding_dimension(self):
        return 3

    def encode(self, texts, **kwargs):
        assert kwargs["normalize_embeddings"] is True  # we always ask for unit vectors
        return np.array([[1.0, 0.0, 0.0] for _ in texts])


def test_embed_returns_float32_matrix():
    embedder = Embedder(model=MockSentenceModel())
    vectors = embedder.embed(["a", "b"])
    assert vectors.shape == (2, 3)
    assert vectors.dtype == np.float32


def test_embed_empty_list():
    embedder = Embedder(model=MockSentenceModel())
    assert embedder.embed([]).shape == (0, 3)


def test_embed_query_shape():
    embedder = Embedder(model=MockSentenceModel())
    assert embedder.embed_query("question").shape == (1, 3)


@pytest.fixture(scope="module")
def real_embedder():
    try:
        return Embedder()
    except Exception as exc:  # pragma: no cover - depends on network/cache
        pytest.skip(f"Real embedding model unavailable: {exc}")


def test_real_model_captures_meaning(real_embedder):
    vectors = real_embedder.embed(
        [
            "How many vacation days do employees get?",
            "Staff receive 25 days of paid annual leave.",
            "The reactor core temperature must stay below 300 degrees.",
        ]
    )
    assert vectors.shape == (3, real_embedder.dimension)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)  # normalised
    related = float(vectors[0] @ vectors[1])
    unrelated = float(vectors[0] @ vectors[2])
    assert related > unrelated
