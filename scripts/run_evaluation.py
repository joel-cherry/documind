"""
Run the benchmark from the command line (same code as the Evaluation page).

    python scripts/run_evaluation.py --mode retrieval          # free, no API key
    python scripts/run_evaluation.py --mode full --delay 4     # uses Gemini (GEMINI_API_KEY)

Results are saved to data/eval_results/<mode>_latest.json and appear in the app.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

from src.embeddings import DEFAULT_EMBEDDING_MODEL, Embedder  # noqa: E402
from src.evaluator import (  # noqa: E402
    build_pipeline_for_pdf,
    evaluate_full,
    evaluate_retrieval,
    load_benchmark,
    save_results,
)
from src.rag_pipeline import DEFAULT_GEMINI_MODEL, GeminiLLM  # noqa: E402
from src.text_chunker import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE  # noqa: E402


def fmt(value, pct=False):
    if value is None:
        return "n/a"
    return f"{value:.1%}" if pct else f"{value:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DocuMind on the benchmark.")
    parser.add_argument("--mode", choices=["retrieval", "full"], default="retrieval")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    parser.add_argument("--delay", type=float, default=4.0, help="seconds between questions (full mode)")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    benchmark = load_benchmark(ROOT / "data" / "benchmark.json")
    pdf = ROOT / "data" / "sample_docs" / benchmark.document
    embedding_model = os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    embedder = Embedder(embedding_model)

    llm, llm_name = None, None
    if args.mode == "full":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            sys.exit("GEMINI_API_KEY is not set. Add it to .env or use --mode retrieval.")
        llm_name = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        llm = GeminiLLM(api_key, llm_name)

    pipeline = build_pipeline_for_pdf(pdf, embedder, llm, args.chunk_size, args.overlap, args.k)
    progress = lambda i, n, qid: print(f"  [{i}/{n}] {qid}", flush=True)  # noqa: E731

    print(f"Evaluating {len(benchmark.items)} questions ({args.mode} mode, {len(pipeline.store)} chunks)...")
    if args.mode == "retrieval":
        rows = evaluate_retrieval(pipeline, benchmark.items, args.k, progress)
    else:
        rows = evaluate_full(pipeline, benchmark.items, embedder, llm, args.k, args.delay, progress)

    config = {
        "benchmark_document": benchmark.document,
        "embedding_model": embedding_model,
        "llm_model": llm_name,
        "chunk_size": args.chunk_size,
        "overlap": args.overlap,
        "k": args.k,
        "chunks_indexed": len(pipeline.store),
    }
    record = save_results(ROOT / "data" / "eval_results" / f"{args.mode}_latest.json", args.mode, rows, config)
    s = record["summary"]

    print("\nResults")
    print(f"  Recall@{args.k}:          {fmt(s['recall_at_k'], pct=True)}")
    print(f"  Avg retrieval time:  {fmt(s['avg_retrieval_s'])} s")
    if args.mode == "full":
        print(f"  Faithfulness:        {fmt(s['faithfulness'], pct=True)}")
        print(f"  Answer relevance:    {fmt(s['answer_relevance'])}")
        print(f"  Answer similarity:   {fmt(s['answer_similarity'])}")
        print(f"  Answer rate:         {fmt(s['answer_rate'], pct=True)}")
        print(f"  Refusal accuracy:    {fmt(s['refusal_accuracy'], pct=True)}")
        print(f"  Avg latency:         {fmt(s['avg_latency_s'])} s (p95 {fmt(s['p95_latency_s'])} s)")
        print(f"  Errors:              {s['errors']}")
    missed = [r["id"] for r in rows if r.get("recall_at_k") is not None and r["recall_at_k"] < 1]
    if missed:
        print(f"  Questions with incomplete retrieval: {', '.join(missed)}")


if __name__ == "__main__":
    main()
