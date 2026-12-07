"""Tests for evaluation metrics. All LLM calls are faked; numbers are checked by hand."""

import json

import numpy as np
import pytest

from src.evaluator import (
    BenchmarkItem,
    Evidence,
    cosine_similarity,
    evaluate_full,
    evaluate_retrieval,
    faithfulness_score,
    load_benchmark,
    parse_json_response,
    recall_at_k,
    save_results,
    load_results,
    strip_citations,
    summarize,
)
from src.rag_pipeline import NOT_FOUND_MESSAGE, RAGPipeline
from src.text_chunker import Chunk
from src.vector_store import SearchResult, VectorStore
from tests.conftest import FakeLLM


def result(text, page):
    return SearchResult(chunk=Chunk(text, "doc.pdf", page, f"id{page}"), score=0.5, rank=1)


# ---------------------------------------------------------------- Recall@K
def test_recall_full_partial_and_none():
    results = [result("The fee is EUR 60 per year.", 2), result("Open on Sundays.", 4)]
    both = [Evidence(2, "EUR 60 per year"), Evidence(4, "open on   sundays")]  # case/space-insensitive
    assert recall_at_k(results, both) == 1.0
    assert recall_at_k(results, [Evidence(2, "EUR 60"), Evidence(5, "missing")]) == 0.5
    assert recall_at_k(results, []) is None  # unanswerable -> excluded


def test_recall_requires_correct_page():
    results = [result("The fee is EUR 60 per year.", 3)]
    assert recall_at_k(results, [Evidence(2, "EUR 60")]) == 0.0


# ------------------------------------------------------------ Faithfulness
def test_faithfulness_counts_supported_claims():
    judge = FakeLLM(
        '```json\n{"claims": [{"claim": "a", "supported": true},'
        ' {"claim": "b", "supported": false}, {"claim": "c", "supported": true},'
        ' {"claim": "d", "supported": true}]}\n```'
    )
    score, claims = faithfulness_score("answer", [result("ctx", 1)], judge)
    assert score == 0.75
    assert len(claims) == 4
    assert "ctx" in judge.prompts[0] and "answer" in judge.prompts[0]


def test_faithfulness_no_claims_returns_none():
    score, _ = faithfulness_score("answer", [], FakeLLM('{"claims": []}'))
    assert score is None


def test_parse_json_with_surrounding_text():
    assert parse_json_response('Here you go: {"claims": []} hope it helps') == {"claims": []}
    with pytest.raises(ValueError):
        parse_json_response("no json at all")


# ------------------------------------------------------------ Helpers
def test_cosine_similarity_values():
    assert cosine_similarity(np.array([1, 0]), np.array([1, 0])) == pytest.approx(1.0)
    assert cosine_similarity(np.array([1, 0]), np.array([0, 1])) == pytest.approx(0.0)
    assert cosine_similarity(np.array([0, 0]), np.array([1, 1])) == 0.0


def test_strip_citations():
    assert strip_citations("Fee is 60 [Source 1]. Open [Source 2, Source 3]") == "Fee is 60 . Open"


# ------------------------------------------------------------ Summary
def test_summarize_hand_calculated():
    rows = [
        {"answerable": True, "recall_at_k": 1.0, "found": True, "faithfulness": 1.0,
         "answer_relevance": 0.8, "answer_similarity": 0.9, "latency_s": 1.0, "retrieval_s": 0.1},
        {"answerable": True, "recall_at_k": 0.5, "found": False, "faithfulness": None,
         "answer_relevance": None, "answer_similarity": None, "latency_s": 3.0, "retrieval_s": 0.1},
        {"answerable": False, "recall_at_k": None, "found": False, "faithfulness": None,
         "answer_relevance": None, "answer_similarity": None, "latency_s": 2.0, "retrieval_s": 0.1},
        {"answerable": True, "error": "quota exceeded"},
    ]
    s = summarize(rows)
    assert s["questions"] == 4 and s["errors"] == 1
    assert s["recall_at_k"] == pytest.approx(0.75)
    assert s["faithfulness"] == pytest.approx(1.0)
    assert s["answer_relevance"] == pytest.approx(0.8)
    assert s["avg_latency_s"] == pytest.approx(2.0)
    assert s["answer_rate"] == pytest.approx(0.5)  # 1 of 2 answerable answered
    assert s["refusal_accuracy"] == pytest.approx(1.0)  # 1 of 1 unanswerable refused


def test_summarize_retrieval_only_has_no_generation_metrics():
    s = summarize([{"answerable": True, "recall_at_k": 1.0, "retrieval_s": 0.01}])
    assert s["recall_at_k"] == 1.0
    assert s["faithfulness"] is None and s["avg_latency_s"] is None and s["answer_rate"] is None


# ------------------------------------------------------------ Runners (end to end, faked LLM)
ITEMS = [
    BenchmarkItem("q1", "When does the greenhouse open?", "At 7 am.", [Evidence(5, "opens at 7 am")]),
    BenchmarkItem("q2", "Who is the chair?", "Not stated.", [], answerable=False),
]
CHUNKS = [
    Chunk("Members pay an annual fee of 40 euros.", "h.pdf", 2, "a"),
    Chunk("The greenhouse opens at 7 am every weekday.", "h.pdf", 5, "b"),
]


@pytest.fixture
def pipeline(fake_embedder):
    store = VectorStore(fake_embedder.dimension)
    store.add(CHUNKS, fake_embedder.embed([c.text for c in CHUNKS]))
    return RAGPipeline(fake_embedder, store, FakeLLM("It opens at 7 am. [Source 1]"), top_k=1)


def test_evaluate_retrieval(pipeline):
    rows = evaluate_retrieval(pipeline, ITEMS, k=1)
    assert rows[0]["recall_at_k"] == 1.0 and rows[0]["retrieved_pages"] == [5]
    assert rows[1]["recall_at_k"] is None


def test_evaluate_full_records_metrics_and_errors(pipeline, fake_embedder):
    class SequenceLLM:
        """First call answers q1, second call refuses q2."""

        def __init__(self):
            self.replies = ["It opens at 7 am. [Source 1]", NOT_FOUND_MESSAGE]

        def generate(self, prompt):
            return self.replies.pop(0)

    pipeline.llm = SequenceLLM()
    judge = FakeLLM('{"claims": [{"claim": "opens at 7 am", "supported": true}]}')
    rows = evaluate_full(pipeline, ITEMS, fake_embedder, judge, k=1)

    assert rows[0]["faithfulness"] == 1.0
    assert 0 <= rows[0]["answer_relevance"] <= 1
    assert rows[0]["correct_behaviour"] is True
    assert rows[1]["found"] is False and rows[1]["correct_behaviour"] is True
    assert len(judge.prompts) == 1  # the judge is not called for "not found" replies

    summary = summarize(rows)
    assert summary["refusal_accuracy"] == 1.0 and summary["answer_rate"] == 1.0


def test_save_and_load_results(tmp_path):
    path = tmp_path / "res.json"
    save_results(path, "retrieval", [{"answerable": True, "recall_at_k": 1.0, "retrieval_s": 0.1}], {"k": 4})
    loaded = load_results(path)
    assert loaded["mode"] == "retrieval" and loaded["summary"]["recall_at_k"] == 1.0
    assert load_results(tmp_path / "missing.json") is None


def test_load_benchmark_validates(tmp_path):
    bad = tmp_path / "b.json"
    bad.write_text(json.dumps({"document": "d", "questions": [
        {"id": "x", "question": "?", "reference_answer": "a", "evidence": [], "answerable": True}]}))
    with pytest.raises(ValueError):
        load_benchmark(bad)
