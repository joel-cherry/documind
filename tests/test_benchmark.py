"""Verifies the benchmark against the real sample PDF.

This is what "manually verified questions" means in practice: every evidence
quote in data/benchmark.json must literally appear on the stated page of
data/sample_docs/greenleaf_handbook.pdf, and unanswerable questions must not
have evidence.
"""

from pathlib import Path

import pytest

from src.evaluator import load_benchmark, normalize
from src.pdf_processor import extract_text_from_pdf

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "data" / "benchmark.json"
PDF = ROOT / "data" / "sample_docs" / "greenleaf_handbook.pdf"


@pytest.fixture(scope="module")
def pages():
    doc = extract_text_from_pdf(PDF.read_bytes(), PDF.name)
    return {p.page_number: normalize(p.text) for p in doc.pages}


def test_benchmark_size_and_ids():
    bench = load_benchmark(BENCHMARK)
    assert 20 <= len(bench.items) <= 30
    assert len({i.id for i in bench.items}) == len(bench.items)
    assert bench.document == PDF.name


def test_every_evidence_quote_is_on_its_page(pages):
    for item in load_benchmark(BENCHMARK).items:
        for ev in item.evidence:
            assert normalize(ev.text) in pages[ev.page], f"{item.id}: '{ev.text}' not on page {ev.page}"


def test_unanswerable_questions_have_no_evidence():
    for item in load_benchmark(BENCHMARK).items:
        if not item.answerable:
            assert item.evidence == []
