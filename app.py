"""
DocuMind - AI-powered document question answering (RAG) with an evaluation harness.

Run locally:   streamlit run app.py

How the app is organised:
    * Sidebar      - navigation, Gemini API key, retrieval settings
    * Dashboard    - overview, session performance metrics
    * Documents    - upload / process / remove PDFs
    * Chat         - ask questions, see answers with page citations
    * Evaluation   - run the benchmark and view real, saved results

Streamlit re-runs this whole script on every click. Anything that must survive a
re-run (documents, chat history, the FAISS index) lives in ``st.session_state``;
expensive objects shared by everyone (the embedding model) use ``st.cache_resource``.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.embeddings import DEFAULT_EMBEDDING_MODEL, Embedder
from src.evaluator import (
    build_pipeline_for_pdf,
    evaluate_full,
    evaluate_retrieval,
    load_benchmark,
    load_results,
    save_results,
)
from src.pdf_processor import Document, PDFProcessingError, extract_text_from_pdf
from src.rag_pipeline import DEFAULT_GEMINI_MODEL, GeminiLLM, LLMError, RAGPipeline, index_document
from src.text_chunker import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE
from src.vector_store import VectorStore

ROOT = Path(__file__).resolve().parent
BENCHMARK_PATH = ROOT / "data" / "benchmark.json"
SAMPLE_DIR = ROOT / "data" / "sample_docs"
# Tests point this at a temporary folder so mocked runs never overwrite real results.
RESULTS_DIR = Path(os.getenv("DOCUMIND_RESULTS_DIR", ROOT / "data" / "eval_results"))

# Chart colours: slots 1 and 2 of a colour-blind-checked categorical palette.
BLUE, ORANGE = "#257de0", "#f47230"

st.set_page_config(page_title="DocuMind", page_icon="📚", layout="wide")
load_dotenv(ROOT / ".env")

st.markdown(
    """
    <style>
      /* Card look for metric tiles; a translucent border works in light AND dark theme */
      [data-testid="stMetric"] {
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 12px;
        padding: 12px 16px;
      }
      .block-container { padding-top: 2rem; max-width: 1200px; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================== configuration
def get_setting(name: str, default: str | None = None) -> str | None:
    """Read a setting from Streamlit secrets (cloud) or environment / .env (local)."""
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:  # no secrets.toml file - that's fine locally
        pass
    return os.getenv(name, default)


@st.cache_resource(show_spinner="Loading the embedding model (the first run downloads ~90 MB)...")
def load_embedder(model_name: str) -> Embedder:
    return Embedder(model_name)


@st.cache_resource(show_spinner=False)
def load_llm(api_key: str, model_name: str) -> GeminiLLM:
    return GeminiLLM(api_key=api_key, model_name=model_name)


EMBEDDING_MODEL = get_setting("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)

try:
    embedder = load_embedder(EMBEDDING_MODEL)
except Exception as exc:  # e.g. no internet on the very first run
    st.error(f"Could not load the embedding model '{EMBEDDING_MODEL}': {exc}")
    st.stop()


# ============================================================== session state
def init_state() -> None:
    defaults = {
        "documents": {},  # name -> Document
        "doc_chunks": {},  # name -> number of chunks
        "store": VectorStore(embedder.dimension),
        "indexed_with": (DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP),
        "messages": [],  # chat history
        "query_log": [],  # timing of every answered question this session
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


init_state()
state = st.session_state


# ============================================================== sidebar
with st.sidebar:
    st.title("📚 DocuMind")
    st.caption("Ask questions about your PDFs, with sources.")
    page = st.radio(
        "Navigate",
        ["🏠 Dashboard", "📄 Documents", "💬 Chat", "📊 Evaluation"],
        label_visibility="collapsed",
    )

    st.divider()
    st.subheader("🔑 Gemini")
    configured_key = get_setting("GEMINI_API_KEY")
    if configured_key:
        api_key = configured_key
        st.success("API key loaded from configuration.", icon="✅")
    else:
        api_key = st.text_input(
            "Gemini API key",
            type="password",
            help="Get a free key at https://aistudio.google.com/apikey . It is kept only in this session.",
        )
        if not api_key:
            st.info("Add a key to enable answers. Upload and retrieval work without one.", icon="ℹ️")
    model_name = st.text_input("Model", value=get_setting("GEMINI_MODEL", DEFAULT_GEMINI_MODEL))

    st.divider()
    st.subheader("⚙️ Retrieval settings")
    chunk_size = st.slider("Chunk size (characters)", 200, 2000, DEFAULT_CHUNK_SIZE, 50)
    overlap = st.slider("Chunk overlap (characters)", 0, 500, DEFAULT_CHUNK_OVERLAP, 25)
    top_k = st.slider("Chunks retrieved per question (k)", 1, 10, 4)
    settings_valid = overlap < chunk_size
    if not settings_valid:
        st.error("Overlap must be smaller than the chunk size.")


def get_llm() -> GeminiLLM | None:
    if not api_key:
        return None
    try:
        return load_llm(api_key, model_name)
    except LLMError as exc:
        st.error(str(exc))
        return None


def rebuild_index() -> None:
    """Re-chunk and re-embed every document with the current settings."""
    store = VectorStore(embedder.dimension)
    for name, document in state.documents.items():
        state.doc_chunks[name] = index_document(document, embedder, store, chunk_size, overlap)
    state.store = store
    state.indexed_with = (chunk_size, overlap)


def add_document(document: Document) -> int:
    if state.indexed_with != (chunk_size, overlap) and len(state.store):
        rebuild_index()  # keep every chunk in the index made with the same settings
    state.indexed_with = (chunk_size, overlap)
    n_chunks = index_document(document, embedder, state.store, chunk_size, overlap)
    state.documents[document.name] = document
    state.doc_chunks[document.name] = n_chunks
    return n_chunks


def fmt(value, kind: str = "num") -> str:
    """Format a metric for display; None means 'not measured' and shows a dash."""
    if value is None:
        return "—"
    if kind == "pct":
        return f"{value:.0%}"
    if kind == "sec":
        return f"{value:.2f} s"
    return f"{value:.2f}"


if state.documents and state.indexed_with != (chunk_size, overlap) and settings_valid:
    with st.sidebar:
        st.warning("Chunk settings changed. Rebuild the index to apply them.")
        if st.button("🔄 Rebuild index", width="stretch"):
            with st.spinner("Re-indexing documents..."):
                rebuild_index()
            st.rerun()


# ============================================================== chart helpers
def score_bar_chart(df: pd.DataFrame, value: str, title: str) -> alt.Chart:
    """One bar per benchmark question for a 0..1 score."""
    return (
        alt.Chart(df, title=title)
        .mark_bar(color=BLUE, cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("id:N", sort=None, title="Question"),
            y=alt.Y(f"{value}:Q", scale=alt.Scale(domain=[0, 1]), title=None),
            tooltip=[alt.Tooltip("id:N", title="Question"), "question:N", alt.Tooltip(f"{value}:Q", format=".2f")],
        )
        .properties(height=260)
    )


def latency_chart(df: pd.DataFrame, label: str) -> alt.Chart:
    """Stacked bars: retrieval time + generation time per question / query."""
    long = df.melt(id_vars=[label], value_vars=["Retrieval", "Generation"], var_name="Stage", value_name="Seconds")
    return (
        alt.Chart(long, title="Response time per question (seconds)")
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, stroke=None)
        .encode(
            x=alt.X(f"{label}:N", sort=None, title=None),
            y=alt.Y("Seconds:Q", stack="zero", title=None),
            color=alt.Color(
                "Stage:N",
                scale=alt.Scale(domain=["Retrieval", "Generation"], range=[BLUE, ORANGE]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[f"{label}:N", "Stage:N", alt.Tooltip("Seconds:Q", format=".2f")],
        )
        .properties(height=260)
    )


# ============================================================== pages
def page_dashboard() -> None:
    st.title("DocuMind")
    st.markdown(
        "**AI-powered document question answering** using Retrieval-Augmented Generation "
        "(Sentence Transformers + FAISS + Gemini), with a built-in evaluation harness."
    )

    total_pages = sum(d.num_pages for d in state.documents.values())
    log = state.query_log
    avg_latency = sum(q["total_s"] for q in log) / len(log) if log else None

    cols = st.columns(5)
    cols[0].metric("Documents", len(state.documents))
    cols[1].metric("Pages", total_pages)
    cols[2].metric("Chunks indexed", len(state.store))
    cols[3].metric("Questions asked", len(log))
    cols[4].metric("Avg response time", fmt(avg_latency, "sec"))

    if not state.documents:
        st.info("No documents yet. Go to **📄 Documents** to upload a PDF or load the sample handbook.", icon="👋")

    st.subheader("How it works")
    steps = [
        ("1. Extract", "PyMuPDF reads the text of every PDF page."),
        ("2. Chunk", f"Pages are split into ~{chunk_size}-character pieces with {overlap} overlap."),
        ("3. Embed", "all-MiniLM-L6-v2 turns each chunk into a 384-number vector."),
        ("4. Retrieve", f"FAISS finds the {top_k} chunks closest to your question."),
        ("5. Generate", "Gemini answers using only those chunks and cites them."),
    ]
    for col, (title, text) in zip(st.columns(5), steps):
        with col.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(text)

    st.subheader("Performance this session")
    if not log:
        st.caption("Ask a question in **💬 Chat** to see response times here.")
    else:
        df = pd.DataFrame(
            {
                "Query": [f"Q{i}" for i in range(1, len(log) + 1)],
                "Question": [q["question"] for q in log],
                "Retrieval": [q["retrieval_s"] for q in log],
                "Generation": [q["generation_s"] for q in log],
                "Answer found": [q["found"] for q in log],
            }
        )
        st.altair_chart(latency_chart(df, "Query"), width="stretch")
        with st.expander("Table view"):
            st.dataframe(df, hide_index=True, width="stretch")

    st.subheader("Latest evaluation")
    full = load_results(RESULTS_DIR / "full_latest.json")
    retrieval = load_results(RESULTS_DIR / "retrieval_latest.json")
    if not full and not retrieval:
        st.caption("No evaluation has been run yet. Open **📊 Evaluation** to run the benchmark.")
    else:
        latest = full or retrieval
        s = latest["summary"]
        cols = st.columns(4)
        cols[0].metric(f"Recall@{latest['config']['k']}", fmt(s["recall_at_k"], "pct"))
        cols[1].metric("Faithfulness", fmt(s.get("faithfulness"), "pct"))
        cols[2].metric("Refusal accuracy", fmt(s.get("refusal_accuracy"), "pct"))
        cols[3].metric("Avg latency", fmt(s.get("avg_latency_s"), "sec"))
        st.caption(f"From the {latest['mode']} run at {latest['timestamp_utc']} (UTC).")


def page_documents() -> None:
    st.title("📄 Documents")
    st.caption(f"Upload PDFs to index them. Current settings: chunk size {chunk_size}, overlap {overlap}.")

    uploads = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)
    col1, col2 = st.columns(2)
    process = col1.button("⚙️ Process uploaded files", type="primary", disabled=not uploads or not settings_valid)
    sample = col2.button("📘 Load sample handbook (fictional)", disabled=not settings_valid)

    to_process: list[tuple[str, bytes]] = []
    if process and uploads:
        to_process = [(f.name, f.getvalue()) for f in uploads]
    if sample:
        to_process = [(p.name, p.read_bytes()) for p in sorted(SAMPLE_DIR.glob("*.pdf"))]

    for name, data in to_process:
        if name in state.documents:
            st.info(f"'{name}' is already indexed - skipped.")
            continue
        with st.spinner(f"Processing {name}..."):
            try:
                start = time.perf_counter()
                document = extract_text_from_pdf(data, name)
                n_chunks = add_document(document)
                elapsed = time.perf_counter() - start
            except PDFProcessingError as exc:
                st.error(str(exc), icon="🚫")
                continue
            except Exception as exc:  # unexpected problem: show it instead of crashing
                st.error(f"Unexpected error while processing '{name}': {exc}", icon="🚫")
                continue
        msg = f"'{name}': {document.num_pages} pages, {document.word_count:,} words, {n_chunks} chunks ({elapsed:.1f} s)."
        if document.empty_pages:
            msg += f" {document.empty_pages} page(s) had no extractable text."
        st.success(msg, icon="✅")

    st.subheader("Indexed documents")
    if not state.documents:
        st.caption("Nothing indexed yet.")
        return

    for name, document in list(state.documents.items()):
        with st.container(border=True):
            cols = st.columns([4, 1, 1, 1, 1])
            cols[0].markdown(f"**{name}**")
            cols[1].metric("Pages", document.num_pages)
            cols[2].metric("Words", f"{document.word_count:,}")
            cols[3].metric("Chunks", state.doc_chunks.get(name, 0))
            if cols[4].button("🗑️ Remove", key=f"remove-{name}"):
                state.store.remove_document(name)
                del state.documents[name]
                state.doc_chunks.pop(name, None)
                st.rerun()
            with st.expander("Preview first page text"):
                st.text(document.pages[0].text[:1500])


def render_sources(sources: list[dict]) -> None:
    with st.expander(f"📎 Sources ({len(sources)})"):
        for s in sources:
            st.markdown(f"**{s['doc']}** — page {s['page']} · similarity {s['score']:.2f}")
            st.caption(s["text"])


def page_chat() -> None:
    st.title("💬 Chat with your documents")
    llm = get_llm()

    if not state.documents:
        st.info("Upload a document in **📄 Documents** first.", icon="📄")
        return
    if llm is None:
        st.warning("Add your Gemini API key in the sidebar to get answers.", icon="🔑")

    top = st.columns([5, 1])
    top[0].caption(f"Searching {len(state.documents)} document(s), {len(state.store)} chunks · model: {model_name}")
    if top[1].button("🧹 Clear chat", width="stretch"):
        state.messages = []
        st.rerun()

    for message in state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                render_sources(message["sources"])
            if message.get("meta"):
                st.caption(message["meta"])

    question = st.chat_input("Ask a question about your documents...", disabled=llm is None)
    if not question:
        return

    state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching documents and generating an answer..."):
                pipeline = RAGPipeline(embedder, state.store, llm, top_k=top_k)
                result = pipeline.answer(question)
        except (LLMError, ValueError) as exc:
            st.error(str(exc), icon="⚠️")
            state.messages.append({"role": "assistant", "content": f"⚠️ {exc}"})
            return

        sources = [
            {"doc": s.chunk.doc_name, "page": s.chunk.page_number, "score": s.score, "text": s.chunk.text}
            for s in (result.cited_sources if result.found else [])
        ]
        meta = (
            f"⏱️ {result.total_seconds:.2f} s "
            f"(retrieval {result.retrieval_seconds:.2f} s, generation {result.generation_seconds:.2f} s)"
        )
        st.markdown(result.answer)
        if sources:
            render_sources(sources)
        st.caption(meta)

    state.messages.append({"role": "assistant", "content": result.answer, "sources": sources, "meta": meta})
    state.query_log.append(
        {
            "question": question,
            "retrieval_s": result.retrieval_seconds,
            "generation_s": result.generation_seconds,
            "total_s": result.total_seconds,
            "found": result.found,
            "time": datetime.now().isoformat(timespec="seconds"),
        }
    )


def show_results(record: dict) -> None:
    """Display one saved evaluation run: headline numbers, charts, table, downloads."""
    s, cfg, mode = record["summary"], record["config"], record["mode"]
    rows = pd.DataFrame(record["rows"])
    st.caption(
        f"Run at {record['timestamp_utc']} (UTC) · {s['questions']} questions · k={cfg['k']} · "
        f"chunk size {cfg['chunk_size']}, overlap {cfg['overlap']} · embeddings: {cfg['embedding_model']}"
        + (f" · LLM: {cfg['llm_model']}" if cfg.get("llm_model") else "")
    )

    if mode == "retrieval":
        cols = st.columns(2)
        cols[0].metric(f"Recall@{cfg['k']}", fmt(s["recall_at_k"], "pct"))
        cols[1].metric("Avg retrieval time", fmt(s["avg_retrieval_s"], "sec"))
    else:
        cols = st.columns(4)
        cols[0].metric(f"Recall@{cfg['k']}", fmt(s["recall_at_k"], "pct"))
        cols[1].metric("Faithfulness", fmt(s["faithfulness"], "pct"))
        cols[2].metric("Answer relevance", fmt(s["answer_relevance"]))
        cols[3].metric("Answer similarity", fmt(s["answer_similarity"]))
        cols = st.columns(4)
        cols[0].metric("Answer rate", fmt(s["answer_rate"], "pct"), help="Answerable questions that got an answer")
        cols[1].metric("Refusal accuracy", fmt(s["refusal_accuracy"], "pct"), help="Unanswerable questions refused")
        cols[2].metric("Avg latency", fmt(s["avg_latency_s"], "sec"))
        cols[3].metric("p95 latency", fmt(s["p95_latency_s"], "sec"))
        if s["errors"]:
            st.warning(f"{s['errors']} question(s) failed (see the 'error' column). They are excluded from averages.")

    answerable = rows[rows["answerable"]] if "answerable" in rows else rows
    if "recall_at_k" in answerable:
        st.altair_chart(score_bar_chart(answerable, "recall_at_k", f"Recall@{cfg['k']} per question"), width="stretch")
    if mode == "full" and "faithfulness" in rows and rows["faithfulness"].notna().any():
        st.altair_chart(score_bar_chart(rows[rows["faithfulness"].notna()], "faithfulness", "Faithfulness per answered question"), width="stretch")
    if mode == "full" and "generation_s" in rows and rows["generation_s"].notna().any():
        lat = rows[rows["generation_s"].notna()].rename(columns={"retrieval_s": "Retrieval", "generation_s": "Generation"})
        st.altair_chart(latency_chart(lat[["id", "Retrieval", "Generation"]], "id"), width="stretch")

    with st.expander("Per-question results (table view)", expanded=False):
        table = rows.drop(columns=["judge_claims"], errors="ignore").copy()
        for col in ("relevant_pages", "retrieved_pages"):
            if col in table:
                table[col] = table[col].apply(lambda v: ", ".join(map(str, v)) if isinstance(v, list) else v)
        st.dataframe(table, hide_index=True, width="stretch")

    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Download CSV", rows.drop(columns=["judge_claims"], errors="ignore").to_csv(index=False),
                       f"documind_{mode}_eval.csv", "text/csv", key=f"csv-{mode}")
    c2.download_button("⬇️ Download JSON", json.dumps(record, indent=2), f"documind_{mode}_eval.json",
                       "application/json", key=f"json-{mode}")


def page_evaluation() -> None:
    st.title("📊 Evaluation")
    st.markdown(
        "The app is tested on a **fixed benchmark**: 25 questions about the fictional *GreenLeaf* handbook "
        "(`data/sample_docs`). Every answerable question has an exact evidence quote and page that an "
        "automated test checks against the PDF. All numbers below come from real runs. Nothing is pre-filled."
    )
    benchmark = load_benchmark(BENCHMARK_PATH)
    pdf_path = SAMPLE_DIR / benchmark.document

    with st.expander("📖 What do the metrics mean?"):
        st.markdown(
            f"""
- **Recall@k**: share of the evidence quotes found in the top-k retrieved chunks (page must match). Tests **retrieval**. No API needed.
- **Faithfulness**: Gemini acts as a judge, splitting each answer into claims and checking each against the retrieved context. Score = supported ÷ total claims. Detects **hallucination**.
- **Answer relevance**: cosine similarity of question and answer embeddings (0–1). A rough "does it address the question" signal; compare runs rather than reading it as a percentage.
- **Answer similarity**: cosine similarity of the answer and the hand-written reference answer.
- **Answer rate / Refusal accuracy**: answerable questions that got an answer, and unanswerable ones that were correctly refused.
- **Latency**: retrieval + generation seconds per question (judge call excluded).
"""
        )
    with st.expander(f"📝 Benchmark questions ({len(benchmark.items)})"):
        st.dataframe(
            pd.DataFrame(
                [
                    {"id": i.id, "question": i.question, "reference answer": i.reference_answer,
                     "pages": ", ".join(map(str, i.relevant_pages)) or "—", "answerable": i.answerable}
                    for i in benchmark.items
                ]
            ),
            hide_index=True,
            width="stretch",
        )

    st.subheader("Run the benchmark")
    st.caption(f"Uses the sidebar settings: chunk size {chunk_size}, overlap {overlap}, k={top_k}.")
    llm = get_llm()
    col1, col2 = st.columns(2)
    with col1.container(border=True):
        st.markdown("**Retrieval only** · free, about 5 seconds")
        run_retrieval = st.button("▶️ Run retrieval evaluation", disabled=not settings_valid)
    with col2.container(border=True):
        st.markdown(f"**Full evaluation** · uses Gemini (up to {2 * len(benchmark.items)} API calls)")
        delay = st.number_input("Pause between questions (s), helps with free-tier rate limits", 0.0, 30.0, 4.0, 1.0)
        run_full = st.button("▶️ Run full evaluation", disabled=llm is None or not settings_valid)
        if llm is None:
            st.caption("Add a Gemini API key in the sidebar to enable this.")

    if run_retrieval or run_full:
        mode = "retrieval" if run_retrieval else "full"
        progress_bar = st.progress(0.0, text="Indexing benchmark document...")

        def progress(i: int, n: int, qid: str) -> None:
            progress_bar.progress(i / n, text=f"Evaluated {qid} ({i}/{n})")

        try:
            pipeline = build_pipeline_for_pdf(pdf_path, embedder, llm, chunk_size, overlap, top_k)
            if mode == "retrieval":
                rows = evaluate_retrieval(pipeline, benchmark.items, top_k, progress)
            else:
                rows = evaluate_full(pipeline, benchmark.items, embedder, llm, top_k, delay, progress)
            config = {
                "benchmark_document": benchmark.document,
                "embedding_model": EMBEDDING_MODEL,
                "llm_model": model_name if mode == "full" else None,
                "chunk_size": chunk_size,
                "overlap": overlap,
                "k": top_k,
                "chunks_indexed": len(pipeline.store),
            }
            save_results(RESULTS_DIR / f"{mode}_latest.json", mode, rows, config)
            progress_bar.empty()
            st.success(f"{mode.title()} evaluation finished and saved.", icon="✅")
        except Exception as exc:
            progress_bar.empty()
            st.error(f"Evaluation failed: {exc}", icon="🚫")

    st.subheader("Results")
    tabs = st.tabs(["Full evaluation", "Retrieval evaluation"])
    for tab, mode in zip(tabs, ["full", "retrieval"]):
        with tab:
            record = load_results(RESULTS_DIR / f"{mode}_latest.json")
            if record:
                show_results(record)
            else:
                st.info(f"No {mode} evaluation results yet. Run it above.", icon="ℹ️")


PAGES = {
    "🏠 Dashboard": page_dashboard,
    "📄 Documents": page_documents,
    "💬 Chat": page_chat,
    "📊 Evaluation": page_evaluation,
}
PAGES[page]()
