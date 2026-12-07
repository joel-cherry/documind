"""
rag_pipeline.py - Step 5: Retrieval-Augmented Generation (RAG).

RAG in one sentence: *find the relevant text first, then let the LLM answer
using only that text.*

    question --embed--> vector --FAISS--> top-k chunks --prompt--> Gemini --> answer

Why not just ask Gemini directly? Gemini has never seen YOUR documents, and
LLMs can "hallucinate" (invent confident-sounding facts). By pasting the
retrieved chunks into the prompt and instructing the model to use only them,
answers become grounded and we can show the sources.

The LLM is hidden behind a tiny interface: any object with a
``generate(prompt) -> str`` method works. ``GeminiLLM`` is the real one; the
tests pass a fake so they never call the paid API.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Protocol

from src.pdf_processor import Document
from src.text_chunker import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, chunk_document
from src.vector_store import SearchResult, VectorStore

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TOP_K = 4
NOT_FOUND_MESSAGE = "I could not find the answer to this question in the uploaded documents."

PROMPT_TEMPLATE = """You are DocuMind, an assistant that answers questions about the user's documents.

RULES:
1. Answer ONLY with information found in the CONTEXT below. Do not use outside knowledge.
2. If the context does not contain the answer, reply with exactly this sentence and nothing else:
   "{not_found}"
3. After each fact, cite the source it came from, e.g. [Source 2].
4. Be concise and clear. Use bullet points for lists.

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""


class LLM(Protocol):
    """Anything with a ``generate`` method can be used as the language model."""

    def generate(self, prompt: str) -> str: ...


class LLMError(Exception):
    """Raised when the language model call fails."""


class GeminiLLM:
    """Calls Google's Gemini API through the official ``google-genai`` SDK."""

    RETRYABLE_CODES = {429, 500, 503}  # rate limit / temporary server problems

    def __init__(
        self,
        api_key: str,
        model_name: str = DEFAULT_GEMINI_MODEL,
        temperature: float = 0.1,
        max_retries: int = 3,
    ):
        if not api_key:
            raise LLMError("A Gemini API key is required.")
        from google import genai  # imported lazily so tests don't need it

        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name
        self.temperature = temperature
        self.max_retries = max_retries

    def generate(self, prompt: str) -> str:
        from google.genai import errors, types

        config = types.GenerateContentConfig(temperature=self.temperature)
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.models.generate_content(
                    model=self.model_name, contents=prompt, config=config
                )
                return (response.text or "").strip()
            except errors.APIError as exc:
                if exc.code in self.RETRYABLE_CODES and attempt < self.max_retries:
                    time.sleep(2 ** (attempt + 1))  # wait 2s, 4s, 8s ... then retry
                    continue
                raise LLMError(f"Gemini API error ({exc.code}): {exc.message}") from exc
            except Exception as exc:  # network problems etc.
                raise LLMError(f"Could not reach Gemini: {exc}") from exc
        raise LLMError("Gemini did not respond after several retries.")


@dataclass
class RAGAnswer:
    question: str
    answer: str
    sources: list[SearchResult]  # all retrieved chunks, best first
    cited: list[int] = field(default_factory=list)  # source numbers the LLM cited (1-based)
    found: bool = True  # False when the model said the answer is not in the documents
    retrieval_seconds: float = 0.0
    generation_seconds: float = 0.0

    @property
    def total_seconds(self) -> float:
        return self.retrieval_seconds + self.generation_seconds

    @property
    def cited_sources(self) -> list[SearchResult]:
        """Sources the answer actually cites; falls back to all retrieved sources."""
        chosen = [self.sources[i - 1] for i in self.cited if 0 < i <= len(self.sources)]
        return chosen or self.sources


def format_context(results: list[SearchResult]) -> str:
    """Turn retrieved chunks into numbered blocks the LLM can cite."""
    blocks = []
    for number, result in enumerate(results, start=1):
        c = result.chunk
        blocks.append(f"[Source {number}] (document: {c.doc_name}, page {c.page_number})\n{c.text}")
    return "\n\n".join(blocks)


def build_prompt(question: str, results: list[SearchResult]) -> str:
    return PROMPT_TEMPLATE.format(
        not_found=NOT_FOUND_MESSAGE, context=format_context(results), question=question.strip()
    )


def is_not_found(answer: str) -> bool:
    """True if the model used the 'not found' reply (tolerant to small wording changes)."""
    normalised = re.sub(r"\s+", " ", answer.lower())
    return "could not find the answer" in normalised


def extract_citations(answer: str) -> list[int]:
    """Find citations such as [Source 2] or [Source 1, Source 3] in the answer."""
    numbers: list[int] = []
    for bracket in re.findall(r"\[([^\]]*Source[^\]]*)\]", answer, flags=re.IGNORECASE):
        for n in re.findall(r"\d+", bracket):
            if int(n) not in numbers:
                numbers.append(int(n))
    return numbers


def index_document(
    document: Document,
    embedder,
    store: VectorStore,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> int:
    """Chunk a document, embed the chunks and add them to the store. Returns the chunk count."""
    chunks = chunk_document(document, chunk_size, overlap)
    store.add(chunks, embedder.embed([c.text for c in chunks]))
    return len(chunks)


class RAGPipeline:
    """Connects the embedder, vector store and LLM."""

    def __init__(self, embedder, store: VectorStore, llm: LLM | None, top_k: int = DEFAULT_TOP_K):
        self.embedder = embedder
        self.store = store
        self.llm = llm
        self.top_k = top_k

    def retrieve(self, question: str, k: int | None = None) -> list[SearchResult]:
        query_vector = self.embedder.embed_query(question)
        return self.store.search(query_vector, k or self.top_k)

    def answer(self, question: str) -> RAGAnswer:
        if not question or not question.strip():
            raise ValueError("Please enter a question.")
        if len(self.store) == 0:
            raise ValueError("No documents indexed yet. Upload a PDF first.")
        if self.llm is None:
            raise LLMError("No language model configured. Add your Gemini API key.")

        start = time.perf_counter()
        results = self.retrieve(question)
        retrieval_seconds = time.perf_counter() - start

        start = time.perf_counter()
        text = self.llm.generate(build_prompt(question, results))
        generation_seconds = time.perf_counter() - start

        if not text:
            text = NOT_FOUND_MESSAGE
        found = not is_not_found(text)
        return RAGAnswer(
            question=question,
            answer=text,
            sources=results,
            cited=extract_citations(text) if found else [],
            found=found,
            retrieval_seconds=retrieval_seconds,
            generation_seconds=generation_seconds,
        )
