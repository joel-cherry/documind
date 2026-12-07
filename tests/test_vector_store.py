import numpy as np
import pytest

from src.text_chunker import Chunk
from src.vector_store import VectorStore

TEXTS = [
    ("solar.pdf", 1, "Solar panels convert sunlight into electricity."),
    ("solar.pdf", 2, "Panel cleaning should happen twice a year."),
    ("garden.pdf", 1, "Tomatoes need six hours of sunlight and regular watering."),
    ("garden.pdf", 4, "Compost improves soil structure and nutrients."),
]


@pytest.fixture
def store(fake_embedder):
    chunks = [Chunk(text=t, doc_name=d, page_number=p, chunk_id=f"{d}-{i}") for i, (d, p, t) in enumerate(TEXTS)]
    vs = VectorStore(fake_embedder.dimension)
    vs.add(chunks, fake_embedder.embed([c.text for c in chunks]))
    return vs


def test_add_and_len(store):
    assert len(store) == 4
    assert store.document_names == ["garden.pdf", "solar.pdf"]


def test_search_returns_most_relevant_chunk_first(store, fake_embedder):
    results = store.search(fake_embedder.embed_query("How often is panel cleaning needed?"), k=2)
    assert len(results) == 2
    assert results[0].chunk.page_number == 2 and results[0].chunk.doc_name == "solar.pdf"
    assert results[0].rank == 1
    assert results[0].score >= results[1].score


def test_search_k_larger_than_store(store, fake_embedder):
    assert len(store.search(fake_embedder.embed_query("compost"), k=50)) == 4


def test_search_empty_store_returns_nothing(fake_embedder):
    assert VectorStore(fake_embedder.dimension).search(fake_embedder.embed_query("x")) == []


def test_add_rejects_wrong_shapes(fake_embedder):
    vs = VectorStore(fake_embedder.dimension)
    chunk = Chunk("t", "d.pdf", 1, "id")
    with pytest.raises(ValueError):
        vs.add([chunk], np.zeros((1, 5), dtype=np.float32))
    with pytest.raises(ValueError):
        vs.add([chunk, chunk], np.zeros((1, fake_embedder.dimension), dtype=np.float32))


def test_remove_document(store, fake_embedder):
    removed = store.remove_document("solar.pdf")
    assert removed == 2
    assert store.document_names == ["garden.pdf"]
    results = store.search(fake_embedder.embed_query("compost soil"), k=1)
    assert results[0].chunk.text.startswith("Compost")


def test_clear(store):
    store.clear()
    assert len(store) == 0 and store.index.ntotal == 0
