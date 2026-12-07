import pymupdf
import pytest

from src.pdf_processor import PDFProcessingError, clean_text, extract_text_from_pdf
from tests.conftest import make_pdf_bytes


def test_extracts_text_and_page_numbers():
    data = make_pdf_bytes(["Hello from page one.", "Second page talks about FAISS."])
    doc = extract_text_from_pdf(data, "sample.pdf")

    assert doc.name == "sample.pdf"
    assert doc.num_pages == 2
    assert [p.page_number for p in doc.pages] == [1, 2]
    assert "page one" in doc.pages[0].text
    assert "FAISS" in doc.pages[1].text
    assert doc.word_count > 0


def test_blank_pages_are_skipped_but_counted():
    data = make_pdf_bytes(["Some text", "", "More text"])
    doc = extract_text_from_pdf(data, "gaps.pdf")

    assert doc.num_pages == 3
    assert [p.page_number for p in doc.pages] == [1, 3]  # original numbers are kept
    assert doc.empty_pages == 1


def test_empty_bytes_raise_error():
    with pytest.raises(PDFProcessingError, match="empty"):
        extract_text_from_pdf(b"", "empty.pdf")


def test_non_pdf_raises_error():
    with pytest.raises(PDFProcessingError, match="not a valid PDF"):
        extract_text_from_pdf(b"this is definitely not a pdf", "fake.pdf")


def test_pdf_without_text_raises_error():
    data = make_pdf_bytes(["", ""])
    with pytest.raises(PDFProcessingError, match="No text"):
        extract_text_from_pdf(data, "blank.pdf")


def test_password_protected_pdf_raises_error():
    doc = pymupdf.open()
    doc.new_page().insert_text((50, 50), "secret")
    data = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="pw", owner_pw="pw")
    doc.close()
    with pytest.raises(PDFProcessingError, match="password"):
        extract_text_from_pdf(data, "locked.pdf")


def test_clean_text_normalises_whitespace_and_hyphens():
    raw = "infor-\nmation   is   here\n\n\n\nnext\x00 para"
    assert clean_text(raw) == "information is here\n\nnext para"
