"""Tests for retrieval + answer generation. Gemini is replaced by FakeLLM (no API calls)."""

import pytest

from src.rag_pipeline import (
    NOT_FOUND_MESSAGE,
    LLMError,
    RAGPipeline,
    build_prompt,
    extract_citations,
    is_not_found,
)
from src.text_chunker import Chunk
from src.vector_store import VectorStore
from tests.conftest import FakeLLM

CHUNKS = [
    Chunk("Members pay an annual fee of 40 euros.", "handbook.pdf", 2, "a"),
    Chunk("The greenhouse opens at 7 am every weekday.", "handbook.pdf", 5, "b"),
    Chunk("Volunteers must complete a safety briefing.", "handbook.pdf", 7, "c"),
]


def make_pipeline(fake_embedder, llm, top_k=2):
    store = VectorStore(fake_embedder.dimension)
    store.add(CHUNKS, fake_embedder.embed([c.text for c in CHUNKS]))
    return RAGPipeline(fake_embedder, store, llm, top_k=top_k)


def test_retrieve_finds_relevant_chunk(fake_embedder):
    pipeline = make_pipeline(fake_embedder, FakeLLM())
    results = pipeline.retrieve("When does the greenhouse open?")
    assert results[0].chunk.page_number == 5


def test_answer_passes_context_to_llm_and_returns_sources(fake_embedder):
    llm = FakeLLM("The greenhouse opens at 7 am. [Source 1]")
    pipeline = make_pipeline(fake_embedder, llm)
    result = pipeline.answer("When does the greenhouse open?")

    prompt = llm.prompts[0]
    assert "greenhouse opens at 7 am" in prompt  # retrieved text is in the prompt
    assert "page 5" in prompt  # with its page number
    assert "When does the greenhouse open?" in prompt
    assert result.found is True
    assert result.cited == [1]
    assert result.cited_sources[0].chunk.page_number == 5
    assert result.total_seconds >= 0


def test_not_found_answer_is_detected(fake_embedder):
    pipeline = make_pipeline(fake_embedder, FakeLLM(NOT_FOUND_MESSAGE))
    result = pipeline.answer("What is the CEO's salary?")
    assert result.found is False
    assert result.cited == []


def test_empty_llm_reply_becomes_not_found(fake_embedder):
    result = make_pipeline(fake_embedder, FakeLLM("")).answer("anything?")
    assert result.answer == NOT_FOUND_MESSAGE and not result.found


def test_errors_for_bad_input(fake_embedder):
    pipeline = make_pipeline(fake_embedder, FakeLLM())
    with pytest.raises(ValueError):
        pipeline.answer("   ")

    empty = RAGPipeline(fake_embedder, VectorStore(fake_embedder.dimension), FakeLLM())
    with pytest.raises(ValueError, match="No documents"):
        empty.answer("question?")

    no_llm = make_pipeline(fake_embedder, None)
    with pytest.raises(LLMError):
        no_llm.answer("question?")


def test_prompt_contains_grounding_rules():
    prompt = build_prompt("Q?", [])
    assert "ONLY" in prompt and NOT_FOUND_MESSAGE in prompt


def test_extract_citations_variants():
    assert extract_citations("A [Source 2]. B [Source 1, Source 3]. C [source 2]") == [2, 1, 3]
    assert extract_citations("no citations") == []


def test_is_not_found_is_tolerant():
    assert is_not_found("I could not find the answer   to this question in the uploaded documents.")
    assert not is_not_found("The fee is 40 euros.")


def test_gemini_llm_is_called_correctly(monkeypatch):
    """Mock the google-genai client to check GeminiLLM without a real API key."""
    from google import genai

    from src.rag_pipeline import GeminiLLM

    calls = {}

    class FakeModels:
        def generate_content(self, model, contents, config):
            calls.update(model=model, contents=contents, temperature=config.temperature)

            class Response:
                text = "  mocked answer  "

            return Response()

    class FakeClient:
        def __init__(self, api_key):
            calls["api_key"] = api_key
            self.models = FakeModels()

    monkeypatch.setattr(genai, "Client", FakeClient)
    llm = GeminiLLM(api_key="test-key", model_name="test-model", temperature=0.0)
    assert llm.generate("hello") == "mocked answer"
    assert calls == {"api_key": "test-key", "model": "test-model", "contents": "hello", "temperature": 0.0}


def test_gemini_llm_requires_key():
    from src.rag_pipeline import GeminiLLM

    with pytest.raises(LLMError):
        GeminiLLM(api_key="")
