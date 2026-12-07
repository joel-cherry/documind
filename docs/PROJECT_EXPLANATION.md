# DocuMind: Project Explanation & Interview Prep

## 1. The 30-second pitch

> "DocuMind is a web app where you upload PDFs and ask questions about them in a chat. It uses Retrieval-Augmented Generation: I split the documents into chunks, embed them with Sentence Transformers, store them in FAISS, and for each question I retrieve the most similar chunks and pass them to Gemini with instructions to answer only from that context and cite the page. I also built an evaluation harness with a 25-question verified benchmark that measures retrieval recall, faithfulness, refusal accuracy and latency. For example, I measured 95.5% Recall@4 and found one question where retrieval fails because a page mixes two topics."

(Only quote numbers you have measured yourself. Re-run the evaluation before an interview and use your own latest results.)

## 2. The full flow, step by step

1. **Upload**: Streamlit's `file_uploader` gives the raw bytes of the PDF.
2. **Extract**: PyMuPDF reads the text page by page. Bad files raise a `PDFProcessingError` that the UI shows as a friendly message.
3. **Chunk**: each page is split into ~800-character chunks with 150 characters of overlap, cut at word boundaries. Each chunk stores `doc_name` and `page_number`.
4. **Embed**: `all-MiniLM-L6-v2` converts every chunk into a 384-dimensional, length-1 (normalised) vector.
5. **Index**: vectors go into a FAISS `IndexFlatIP`. For normalised vectors, inner product = cosine similarity.
6. **Ask**: the question is embedded with the same model, and FAISS returns the top-k most similar chunks.
7. **Prompt**: chunks are numbered `[Source 1]…[Source k]` with their document and page, and the prompt says *answer only from the context, cite sources, otherwise reply with the exact "not found" sentence*.
8. **Generate**: Gemini answers. The app parses the `[Source n]` citations to show which pages were used, and times retrieval and generation separately.
9. **Evaluate**: a fixed benchmark runs through the same pipeline, and metrics are computed and saved with their settings and a timestamp.

## 3. Key design decisions (and why)

| Decision | Reason |
|---|---|
| Chunk per page | Every chunk has exactly one page number, so citations are always correct. Trade-off: a sentence that crosses a page break is split. |
| Overlap between chunks | A fact cut at a chunk boundary still appears complete in one chunk. |
| `IndexFlatIP` (exact search) | Simple and exact. Fast enough for thousands of chunks. Approximate indexes (IVF, HNSW) only matter at millions. |
| Local embeddings | Free, private, no rate limits. Only the final answer uses a paid API. |
| LLM behind a `generate()` interface | Tests swap in a fake LLM, so they run offline and for free, and the model provider can be changed easily. |
| Custom metrics instead of RAGAS | Fewer heavy dependencies and every calculation is readable. The faithfulness metric follows the RAGAS idea (claim-level checking). |
| Fictional benchmark document | Gemini can't know the answers already, so correct answers prove retrieval worked. |
| Evidence quotes checked by a test | The "verified" benchmark is enforced automatically, not just claimed. |
| Unanswerable questions in the benchmark | Measures whether the system admits "I don't know" instead of hallucinating. |
| Results only from real runs | Saved JSON contains timestamp and settings. Tests write to a temp folder so mock results never overwrite real ones. |

## 4. What I learned / what went wrong

- **Chunk size matters.** With 800-character chunks each handbook page became one chunk. A page mixing "opening hours" and "tool library" produced an embedding dominated by opening hours, so the tool-library question (q16) wasn't retrieved. Recall@1 was 79.5%, rising to 95.5% at k=4.
- **Library versions move fast.** Model names get deprecated (e.g. `gemini-2.5-flash` was retired), so the model name is a setting, not hard-coded. Streamlit deprecated `use_container_width`.
- **Test helpers can be wrong too.** My hashing fake embedder had collisions with too few buckets and failed a test. The bug was in the test tool, not the app.

## 5. Interview questions and model answers

**Q1. What is RAG and why use it instead of fine-tuning?**
RAG retrieves relevant text at question time and gives it to the LLM as context. Compared with fine-tuning it's cheaper, works immediately with new documents, can cite sources, and reduces hallucination. Fine-tuning changes the model's behaviour or style, but it's a poor way to teach it specific facts.

**Q2. What is an embedding?**
A vector of numbers that represents the meaning of a text. Texts with similar meaning have vectors pointing in similar directions, measured by cosine similarity.

**Q3. Why normalise embeddings?**
For unit-length vectors, the dot product equals cosine similarity, so FAISS's fast inner-product index gives cosine scores directly.

**Q4. How do you choose chunk size and overlap?**
Small chunks give precise matches but may miss context. Large chunks keep context but blur the embedding and use more tokens. I tested 400 vs 800 characters and k = 1, 2, 4 on my benchmark and chose based on Recall@k.

**Q5. What does FAISS do? Would you use it in production?**
FAISS does fast similarity search over vectors. For millions of vectors I'd use an approximate index (HNSW/IVF) or a managed vector database (pgvector, Pinecone, Qdrant) with persistence and metadata filtering.

**Q6. How do you stop the model from hallucinating?**
The prompt restricts answers to the provided context and defines an exact "not found" reply. I use low temperature and show sources so users can verify. I measure faithfulness with an LLM judge and refusal accuracy with unanswerable questions.

**Q7. Explain your faithfulness metric. What are its weaknesses?**
Gemini splits the answer into claims and marks each one supported or not by the retrieved context, and the score is the supported fraction. Weaknesses: the judge is an LLM and can be wrong, and the same model family judging itself may be lenient. Better options are a different judge model or human spot checks.

**Q8. Difference between Recall@k and faithfulness?**
Recall@k evaluates *retrieval* (did the right text reach the model?). Faithfulness evaluates *generation* (did the model stick to that text?). An answer can be faithful to the wrong chunks, or the right chunk can be retrieved and then ignored, so you need both.

**Q9. Your answer relevance metric is cosine similarity. Is that good?**
It's a cheap proxy. Short correct answers can score lower than long vague ones. RAGAS generates questions from the answer and compares them to the original, which is better but costs extra LLM calls. I document it as a relative signal.

**Q10. How would you improve retrieval?**
Hybrid search (BM25 keyword + vectors), a cross-encoder re-ranker, query rewriting, smarter chunking (by headings/paragraphs), and metadata filters.

**Q11. How did you test code that calls a paid API?**
The LLM sits behind a `generate()` interface. Tests inject a `FakeLLM`, and for `GeminiLLM` itself I monkeypatch the `genai.Client` and check the model, prompt and temperature passed. The whole Streamlit app is smoke-tested with `AppTest`.

**Q12. How do you keep the API key safe?**
It's read from `st.secrets` (cloud) or a `.env` file (local). Both are in `.gitignore`, and the repo only has `.example` templates. If a key leaked, I'd revoke and rotate it.

**Q13. Why is Streamlit state tricky?**
Streamlit re-runs the whole script on every interaction. Per-user data (chat history, FAISS index) lives in `st.session_state`. The heavy embedding model is loaded once with `st.cache_resource`.

**Q14. What happens with a scanned PDF?**
PyMuPDF finds no text layer, so the app shows "no extractable text, OCR not supported". Adding OCR (Tesseract) is a listed improvement.

**Q15. How does latency break down, and how would you reduce it?**
Retrieval takes milliseconds locally and generation dominates. To reduce it: a smaller/faster model, fewer or shorter chunks in the prompt, streaming the response, and caching repeated questions.

**Q16. How would you scale to many users and documents?**
Persist the index in a vector database, process uploads in a background job, add per-user document isolation, cache embeddings, and add rate limiting and monitoring.

## 6. CV bullet points (fill in your own measured numbers)

- Built **DocuMind**, a RAG document Q&A web app (Python, Streamlit, Gemini, Sentence Transformers, FAISS, PyMuPDF) with page-level source citations and "not found" handling.
- Designed an evaluation harness with a 25-question benchmark (evidence verified by automated tests), measuring Recall@k, LLM-judged faithfulness, refusal accuracy and latency. Achieved **95.5% Recall@4** (measured 2026-12-07) and **__% faithfulness** (fill in after your full run).
- Wrote 58 pytest tests including headless UI tests, with the LLM API mocked. Deployed on Streamlit Community Cloud with secrets management.
