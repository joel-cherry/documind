"""
evaluator.py - Step 6: measure how well the RAG system works.

"It looks good" is not a measurement. This module runs a fixed set of
questions with known answers (data/benchmark.json) through the pipeline and
computes the metrics below. All metrics are custom, simple and documented here
(we deliberately avoid the RAGAS library to keep dependencies small and every
calculation readable).

RETRIEVAL (no API key needed)
    Recall@K - For each answerable question the benchmark lists "evidence":
               short exact quotes from the document plus their page number.
               An evidence item counts as retrieved if its text appears inside
               one of the top-K chunks from the same page.
               Recall@K = retrieved evidence items / all evidence items.
               1.0 means everything needed to answer was given to the LLM.

GENERATION (needs Gemini)
    Faithfulness     - "Is every statement in the answer backed by the retrieved
                       context?" Gemini acts as a judge: it splits the answer into
                       claims and marks each one supported / not supported.
                       Score = supported claims / total claims (0..1).
                       Not computed for "not found" replies (they make no claims).
    Answer relevance - Cosine similarity between the embedding of the question and
                       the embedding of the answer (0..1). A cheap proxy for "does
                       the answer address the question?". Typical values for good
                       answers with all-MiniLM-L6-v2 are ~0.5-0.9; compare runs
                       relatively rather than reading it as a percentage.
    Answer similarity- Cosine similarity between the answer and the hand-written
                       reference answer (0..1). A proxy for correctness.
    Refusal accuracy - For questions the document cannot answer: share where the
                       system correctly replied "not found".
    Answer rate      - For answerable questions: share where the system did NOT
                       wrongly refuse.
    Latency          - Seconds for retrieval + generation per question
                       (the judge call is not included).

Results are only ever produced by actually running the pipeline. Nothing in
this module invents or hard-codes scores.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np

from src.pdf_processor import extract_text_from_pdf
from src.rag_pipeline import LLMError, RAGPipeline, format_context, index_document
from src.vector_store import SearchResult, VectorStore


# --------------------------------------------------------------------------- data
@dataclass
class Evidence:
    page: int
    text: str


@dataclass
class BenchmarkItem:
    id: str
    question: str
    reference_answer: str
    evidence: list[Evidence] = field(default_factory=list)
    answerable: bool = True

    @property
    def relevant_pages(self) -> list[int]:
        return sorted({e.page for e in self.evidence})


@dataclass
class Benchmark:
    document: str
    description: str
    items: list[BenchmarkItem]


def load_benchmark(path: str | Path) -> Benchmark:
    """Read and validate the benchmark JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items = []
    for q in raw["questions"]:
        item = BenchmarkItem(
            id=q["id"],
            question=q["question"],
            reference_answer=q["reference_answer"],
            evidence=[Evidence(page=int(e["page"]), text=e["text"]) for e in q.get("evidence", [])],
            answerable=bool(q.get("answerable", True)),
        )
        if item.answerable and not item.evidence:
            raise ValueError(f"Benchmark item {item.id} is answerable but has no evidence.")
        items.append(item)
    return Benchmark(document=raw["document"], description=raw.get("description", ""), items=items)


# ----------------------------------------------------------------------- helpers
def normalize(text: str) -> str:
    """Lower-case and collapse whitespace so line breaks don't break matching."""
    return re.sub(r"\s+", " ", text).strip().lower()


def strip_citations(text: str) -> str:
    return re.sub(r"\[[^\]]*source[^\]]*\]", "", text, flags=re.IGNORECASE).strip()


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=np.float32).ravel(), np.asarray(b, dtype=np.float32).ravel()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b) / denom if denom else 0.0


# ----------------------------------------------------------------------- metrics
def recall_at_k(results: list[SearchResult], evidence: list[Evidence]) -> float | None:
    """Share of evidence items contained in a retrieved chunk from the same page.

    Returns None when there is no evidence (unanswerable question) - such
    questions are excluded from the average instead of counting as 0 or 1.
    """
    if not evidence:
        return None
    found = 0
    for item in evidence:
        needle = normalize(item.text)
        if any(r.chunk.page_number == item.page and needle in normalize(r.chunk.text) for r in results):
            found += 1
    return found / len(evidence)


def answer_relevance(question: str, answer: str, embedder) -> float:
    vectors = embedder.embed([question, strip_citations(answer)])
    return max(0.0, cosine_similarity(vectors[0], vectors[1]))


def answer_similarity(answer: str, reference: str, embedder) -> float:
    vectors = embedder.embed([strip_citations(answer), reference])
    return max(0.0, cosine_similarity(vectors[0], vectors[1]))


FAITHFULNESS_PROMPT = """You are a strict fact-checker.

Task:
1. Split the ANSWER into short, self-contained factual claims. Ignore citation markers like [Source 1].
2. For each claim decide whether it is directly supported by the CONTEXT (true) or not (false).
   A claim is supported only if the context states it or it follows directly from it.

Return ONLY valid JSON in this exact format, with no extra text:
{{"claims": [{{"claim": "<claim text>", "supported": true}}]}}

CONTEXT:
{context}

ANSWER:
{answer}
"""


def parse_json_response(text: str) -> dict:
    """Parse JSON from an LLM reply, tolerating ```json fences or text around it."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise ValueError(f"Judge did not return JSON: {text[:200]!r}")
        return json.loads(match.group(0))


def faithfulness_score(answer: str, results: list[SearchResult], judge) -> tuple[float | None, list[dict]]:
    """Ask the judge LLM which claims are supported. Returns (score, claims)."""
    prompt = FAITHFULNESS_PROMPT.format(context=format_context(results), answer=answer)
    data = parse_json_response(judge.generate(prompt))
    claims = [c for c in data.get("claims", []) if isinstance(c, dict) and "supported" in c]
    if not claims:
        return None, []
    supported = sum(1 for c in claims if c["supported"] is True or str(c["supported"]).lower() == "true")
    return supported / len(claims), claims


# ----------------------------------------------------------------------- runners
ProgressCallback = Callable[[int, int, str], None]


def build_pipeline_for_pdf(pdf_path: str | Path, embedder, llm, chunk_size: int, overlap: int, k: int) -> RAGPipeline:
    """Index a single PDF in a fresh store (used for the benchmark document)."""
    pdf_path = Path(pdf_path)
    document = extract_text_from_pdf(pdf_path.read_bytes(), pdf_path.name)
    store = VectorStore(embedder.dimension)
    index_document(document, embedder, store, chunk_size, overlap)
    return RAGPipeline(embedder, store, llm, top_k=k)


def evaluate_retrieval(
    pipeline: RAGPipeline,
    items: list[BenchmarkItem],
    k: int,
    progress: ProgressCallback | None = None,
) -> list[dict]:
    """Retrieval-only evaluation (fast, free, no LLM)."""
    rows = []
    for i, item in enumerate(items, start=1):
        start = time.perf_counter()
        results = pipeline.retrieve(item.question, k)
        elapsed = time.perf_counter() - start
        rows.append(
            {
                "id": item.id,
                "question": item.question,
                "answerable": item.answerable,
                "relevant_pages": item.relevant_pages,
                "retrieved_pages": [r.chunk.page_number for r in results],
                "top_score": round(results[0].score, 4) if results else None,
                "recall_at_k": recall_at_k(results, item.evidence),
                "retrieval_s": elapsed,
            }
        )
        if progress:
            progress(i, len(items), item.id)
    return rows


def evaluate_full(
    pipeline: RAGPipeline,
    items: list[BenchmarkItem],
    embedder,
    judge,
    k: int,
    delay_seconds: float = 0.0,
    progress: ProgressCallback | None = None,
) -> list[dict]:
    """End-to-end evaluation: retrieval + Gemini answer + metrics.

    ``delay_seconds`` pauses between questions to stay under free-tier rate limits.
    A failed question is recorded with its error message instead of stopping the run.
    """
    pipeline.top_k = k
    rows = []
    for i, item in enumerate(items, start=1):
        row: dict = {
            "id": item.id,
            "question": item.question,
            "answerable": item.answerable,
            "reference_answer": item.reference_answer,
            "relevant_pages": item.relevant_pages,
            "error": None,
        }
        try:
            result = pipeline.answer(item.question)
            row.update(
                answer=result.answer,
                found=result.found,
                retrieved_pages=[s.chunk.page_number for s in result.sources],
                recall_at_k=recall_at_k(result.sources, item.evidence),
                retrieval_s=result.retrieval_seconds,
                generation_s=result.generation_seconds,
                latency_s=result.total_seconds,
                faithfulness=None,
                answer_relevance=None,
                answer_similarity=None,
            )
            if result.found:
                try:
                    row["faithfulness"], row["judge_claims"] = faithfulness_score(
                        result.answer, result.sources, judge
                    )
                except (LLMError, ValueError) as exc:  # judge failed: keep the answer, skip this metric
                    row["judge_error"] = str(exc)
                row["answer_relevance"] = answer_relevance(item.question, result.answer, embedder)
                if item.answerable:
                    row["answer_similarity"] = answer_similarity(result.answer, item.reference_answer, embedder)
            row["correct_behaviour"] = result.found == item.answerable
        except (LLMError, ValueError) as exc:
            row["error"] = str(exc)
        rows.append(row)
        if progress:
            progress(i, len(items), item.id)
        if delay_seconds and i < len(items):
            time.sleep(delay_seconds)
    return rows


# ----------------------------------------------------------------------- summary
def _mean(values: list) -> float | None:
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def summarize(rows: list[dict]) -> dict:
    """Aggregate per-question rows into headline numbers (None = not measured)."""
    ok = [r for r in rows if not r.get("error")]
    answerable = [r for r in ok if r["answerable"]]
    unanswerable = [r for r in ok if not r["answerable"]]
    latencies = [r["latency_s"] for r in ok if r.get("latency_s") is not None]
    retrieval_times = [r["retrieval_s"] for r in ok if r.get("retrieval_s") is not None]
    has_answers = any("found" in r for r in ok)

    summary = {
        "questions": len(rows),
        "errors": len(rows) - len(ok),
        "recall_at_k": _mean([r.get("recall_at_k") for r in answerable]),
        "avg_retrieval_s": _mean(retrieval_times),
        "faithfulness": _mean([r.get("faithfulness") for r in ok]),
        "answer_relevance": _mean([r.get("answer_relevance") for r in answerable]),
        "answer_similarity": _mean([r.get("answer_similarity") for r in answerable]),
        "avg_latency_s": _mean(latencies),
        "p95_latency_s": float(np.percentile(latencies, 95)) if latencies else None,
        "answer_rate": None,
        "refusal_accuracy": None,
    }
    if has_answers:
        if answerable:
            summary["answer_rate"] = sum(r["found"] for r in answerable) / len(answerable)
        if unanswerable:
            summary["refusal_accuracy"] = sum(not r["found"] for r in unanswerable) / len(unanswerable)
    return summary


def save_results(path: str | Path, mode: str, rows: list[dict], config: dict) -> dict:
    """Save a run (with timestamp and settings) as JSON and return the saved record."""
    record = {
        "mode": mode,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": config,
        "summary": summarize(rows),
        "rows": rows,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def load_results(path: str | Path) -> dict | None:
    path = Path(path)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
