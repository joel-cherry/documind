# 📚 DocuMind

**AI-powered document question answering with Retrieval-Augmented Generation (RAG) and a lightweight evaluation harness.**

Upload PDFs, ask questions in a chat, and get answers grounded in your documents with page-level source citations. A built-in benchmark measures retrieval quality, faithfulness, relevance and latency.

**Stack:** Python · Streamlit · Gemini API (`google-genai`) · Sentence Transformers · FAISS · PyMuPDF · pytest

---

## Features

| Area | What it does |
|---|---|
| PDF upload | Multi-file upload, page-by-page text extraction, clear errors for empty / corrupt / password-protected / scanned PDFs |
| Chunking | Configurable chunk size and overlap; every chunk keeps its document name and page number |
| Retrieval | `all-MiniLM-L6-v2` embeddings (local, free) stored in a FAISS cosine-similarity index |
| Answering | Gemini answers **only** from retrieved context, cites `[Source n]`, and says so when the answer isn't in the documents |
| Chat | Multi-turn chat history, loading spinners, error messages, expandable source passages, timing per answer |
| Evaluation | 25-question benchmark (22 answerable, 3 unanswerable): Recall@k, Faithfulness, Answer relevance, Answer similarity, Refusal accuracy, Latency |
| UI | Dashboard, Documents, Chat and Evaluation pages; light/dark theme follows the system (switchable in ⋮ → Settings) |

## Architecture

```
 PDF ──► pdf_processor ──► text_chunker ──► embeddings ──► vector_store (FAISS)
                                                                 │
 question ──► embeddings ──► vector_store.search(top-k) ─────────┘
                                   │
                                   ▼
                     rag_pipeline: prompt = rules + numbered sources + question
                                   │
                                   ▼
                          Gemini ──► answer + [Source n] citations
```

## Project structure

```
documind/
├── app.py                    # Streamlit UI (4 pages + sidebar)
├── requirements.txt
├── .env.example              # template for local secrets
├── .streamlit/
│   ├── config.toml           # theme + upload limit
│   └── secrets.toml.example  # template for Streamlit Cloud secrets
├── src/
│   ├── pdf_processor.py      # PDF → pages of text
│   ├── text_chunker.py       # pages → overlapping chunks (with page numbers)
│   ├── embeddings.py         # text → normalised vectors (Sentence Transformers)
│   ├── vector_store.py       # FAISS index + chunk metadata, search, remove
│   ├── rag_pipeline.py       # retrieval + prompt + Gemini client
│   └── evaluator.py          # benchmark loading, metrics, runners, summaries
├── data/
│   ├── benchmark.json        # 25 verified questions with evidence + pages
│   ├── sample_docs/          # fictional GreenLeaf handbook (benchmark document)
│   └── eval_results/         # saved results of real evaluation runs
├── scripts/
│   ├── create_sample_pdf.py  # regenerates the sample PDF
│   └── run_evaluation.py     # run the benchmark from the terminal
└── tests/                    # pytest suite (Gemini is mocked)
```

## How each module works (in plain language)

1. **`pdf_processor.py`** opens the PDF with PyMuPDF and reads the text one page at a time, keeping the page number. If the file is empty, not a PDF, locked, or has no text (a scanned image), you get a friendly error instead of a crash.
2. **`text_chunker.py`** cuts each page into pieces of about 800 characters. Neighbouring pieces overlap by 150 characters so a sentence cut at a border still appears whole in one chunk. Cuts happen at spaces, never in the middle of a word. Chunks never cross pages, so every chunk has exactly one page number.
3. **`embeddings.py`**: a small neural network (`all-MiniLM-L6-v2`) turns text into 384 numbers that capture its *meaning*. Similar meanings produce similar vectors. The model runs on your CPU, free.
4. **`vector_store.py`**: FAISS stores the vectors. To answer a question it compares the question vector with every chunk vector (cosine similarity) and returns the top *k*.
5. **`rag_pipeline.py`** puts it together: it embeds the question, retrieves the top-k chunks, builds a prompt ("answer ONLY from these numbered sources, cite them, otherwise say you couldn't find it"), calls Gemini, and records how long retrieval and generation took.
6. **`evaluator.py`** runs fixed benchmark questions through the pipeline and computes the metrics below.

## Evaluation methodology

The benchmark document is a **fictional** handbook (`data/sample_docs/greenleaf_handbook.pdf`), so Gemini can't answer from what it already knows: a correct answer shows that retrieval worked. Each answerable question stores an exact evidence quote and its page. `tests/test_benchmark.py` checks that every quote really appears on that page.

| Metric | Definition | Needs API? |
|---|---|---|
| **Recall@k** | evidence quotes found inside the top-k chunks from the correct page ÷ all evidence quotes | No |
| **Faithfulness** | Gemini as judge: split the answer into claims and mark each supported/unsupported by the retrieved context. Score = supported ÷ total | Yes |
| **Answer relevance** | cosine similarity of question and answer embeddings (a rough proxy; compare runs relatively) | Yes (answer) |
| **Answer similarity** | cosine similarity of answer and hand-written reference answer | Yes (answer) |
| **Answer rate** | answerable questions that were *not* wrongly refused | Yes |
| **Refusal accuracy** | unanswerable questions correctly refused | Yes |
| **Latency** | retrieval + generation seconds per question (avg and p95) | Yes |

Why custom metrics instead of RAGAS? RAGAS needs LangChain plus an LLM wrapper, and its API changes often. The metrics here follow the same ideas (faithfulness is RAGAS-style claim checking) in about 100 readable lines with no extra dependencies.

**Limitations (be honest about these in interviews):** the LLM judge can make mistakes too. Embedding-based relevance is only a proxy. 25 questions on one short document is a small sample. Recall uses exact string matching of evidence.

Results are written only by real runs (`data/eval_results/*_latest.json`), along with the timestamp and settings used.

## Run locally (Windows / macOS / Linux)

**Prerequisites:** Python 3.10–3.13 and a free Gemini API key from <https://aistudio.google.com/apikey>.

```bash
# 1. Go to the project folder
cd documind

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies (PyTorch is large, so the first install takes a few minutes)
pip install -r requirements.txt

# 4. Add your API key
copy .env.example .env        # Windows   (macOS/Linux: cp .env.example .env)
# then open .env and replace "paste-your-key-here" with your key

# 5. Start the app
streamlit run app.py
```

The app opens at <http://localhost:8501>. Click **📄 Documents → Load sample handbook**, then ask questions in **💬 Chat**, such as *"How much does a family membership cost?"*.

> You can also skip step 4 and paste the key into the sidebar. It's only kept for that browser session.
>
> **Tip (Windows):** if PowerShell blocks `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once. If the project sits inside a OneDrive folder, consider moving it out, since OneDrive will try to sync the large `.venv` folder.

### Run the tests

```bash
pytest -v
```

Gemini calls are mocked in the tests. One test loads the real embedding model and skips itself if the model can't be downloaded.

### Run the evaluation from the terminal

```bash
python scripts/run_evaluation.py --mode retrieval        # free, no API key
python scripts/run_evaluation.py --mode full --delay 4   # uses Gemini, ~45 API calls
```

## Deploy to Streamlit Community Cloud

1. **Push to GitHub** (from the `documind` folder):
   ```bash
   git init
   git add .
   git status          # check that .env and .streamlit/secrets.toml are NOT listed
   git commit -m "DocuMind: RAG document Q&A with evaluation"
   git branch -M main
   git remote add origin https://github.com/<your-username>/documind.git
   git push -u origin main
   ```
2. Go to <https://share.streamlit.io>, sign in with GitHub and click **Create app**.
3. Choose your repository, branch `main`, main file `app.py`. Under **Advanced settings** pick Python 3.12 or 3.13.
4. In **Advanced settings → Secrets**, paste:
   ```toml
   GEMINI_API_KEY = "your-real-key"
   GEMINI_MODEL = "gemini-3.5-flash-lite"
   ```
5. Click **Deploy**. The first build installs PyTorch and downloads the embedding model, so expect several minutes.

**Security:** the key is read from `st.secrets` (cloud) or `.env` (local), and both are excluded from git by `.gitignore`. Never paste a key into the code. If a key is ever committed, revoke it in Google AI Studio immediately and create a new one.

**Troubleshooting**
- *"model not found" / 404 from Gemini:* Google retires model names over time. Check the current list at <https://ai.google.dev/gemini-api/docs/models> and set `GEMINI_MODEL`.
- *429 / quota errors during evaluation:* the free tier limits requests per minute. Increase the pause between questions.
- *App runs out of memory on the cloud:* the free tier has limited RAM. Upload smaller PDFs, or reboot the app from the Cloud dashboard.
- *Uploaded documents disappear after a restart:* that's expected. The index lives in memory for each session.

## Possible improvements

- OCR for scanned PDFs (e.g. Tesseract)
- Hybrid search (BM25 + vectors) and a re-ranker
- Persist the FAISS index to disk between sessions
- Streaming answers token by token
- Larger, multi-document benchmark; compare chunk sizes and models systematically
