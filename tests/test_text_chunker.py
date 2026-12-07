import pytest

from src.pdf_processor import Document, PageText
from src.text_chunker import chunk_document, chunk_text

LONG_TEXT = " ".join(f"word{i}" for i in range(500))  # ~3,900 characters


def test_short_text_is_one_chunk():
    assert chunk_text("A short sentence.", chunk_size=100, overlap=10) == ["A short sentence."]


def test_empty_text_gives_no_chunks():
    assert chunk_text("   \n  ", chunk_size=100, overlap=10) == []


def test_chunks_respect_max_size():
    chunks = chunk_text(LONG_TEXT, chunk_size=300, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)


def test_chunks_do_not_split_words():
    words = set(LONG_TEXT.split())
    for chunk in chunk_text(LONG_TEXT, chunk_size=300, overlap=50):
        assert set(chunk.split()) <= words  # every token is a complete original word


def test_consecutive_chunks_overlap():
    chunks = chunk_text(LONG_TEXT, chunk_size=300, overlap=60)
    for first, second in zip(chunks, chunks[1:]):
        assert first.split()[-1] in second.split()[:15]  # end of one chunk reappears


def test_no_overlap_covers_all_words_exactly_once():
    chunks = chunk_text(LONG_TEXT, chunk_size=300, overlap=0)
    assert " ".join(chunks).split() == LONG_TEXT.split()


def test_all_text_is_covered_with_overlap():
    chunks = chunk_text(LONG_TEXT, chunk_size=250, overlap=40)
    covered = set(" ".join(chunks).split())
    assert covered == set(LONG_TEXT.split())


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, -1)])
def test_invalid_settings_raise(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("text", chunk_size=size, overlap=overlap)


def test_chunk_document_keeps_metadata():
    doc = Document(
        name="report.pdf",
        num_pages=3,
        pages=[PageText(1, LONG_TEXT), PageText(3, "Final page text.")],
    )
    chunks = chunk_document(doc, chunk_size=400, overlap=50)

    assert all(c.doc_name == "report.pdf" for c in chunks)
    assert {c.page_number for c in chunks} == {1, 3}
    assert chunks[-1].text == "Final page text."
    assert len({c.chunk_id for c in chunks}) == len(chunks)  # ids are unique
