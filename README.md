# StudyMate — AI Study Assistant (RAG)

Upload your lecture notes or PDFs, ask questions in plain language, and get
answers **grounded in your own material with page citations** — plus an
automatic summary, flashcards, and a practice quiz.

Built as a Retrieval-Augmented Generation (RAG) project with **hybrid
retrieval**: TF-IDF (sparse, exact terms) + dense embeddings in a **FAISS**
vector index (semantic paraphrases), fused with Reciprocal Rank Fusion.
It still runs with zero API keys and zero required packages — semantic
embeddings and FAISS switch on automatically when installed.

## Run it

```bash
python3 app.py
# open http://localhost:8000
```

Tap **“Try sample notes”** for an instant demo, or upload your own
`.txt` / `.md` notes. For PDF uploads, install the one optional dependency:

```bash
pip install pypdf
```

### Semantic embeddings + FAISS (recommended)

```bash
pip install -r requirements-embeddings.txt   # faiss-cpu + fastembed
python3 app.py
```

The first run downloads the embedding model (`BAAI/bge-small-en-v1.5`,
384 dimensions) once and caches it. Prefer PyTorch? Install
`sentence-transformers` instead and it will be picked up automatically
(model `all-MiniLM-L6-v2`). Control the provider explicitly:

```bash
STUDY_MATE_EMBEDDER=fastembed             # or sentence-transformers
STUDY_MATE_EMBEDDER=hashing               # zero-dependency fallback (not semantic)
STUDY_MATE_EMBEDDER=off                   # TF-IDF only
EMBEDDING_MODEL=BAAI/bge-base-en-v1.5     # any model your provider supports
```

The UI status line and `/api/stats` always report which embedder, dimension
and vector backend (`faiss-IndexFlatIP` or exact-cosine fallback) are live,
and every citation shows its TF-IDF and dense component scores.

### Optional: LLM-generated answers

```bash
export OPENAI_API_KEY=sk-...
python3 app.py
```

Retrieval stays the same; the retrieved chunks are sent to the LLM with an
instruction to answer only from the notes and cite sources. Without a key,
answers are *extractive* — composed directly from the most relevant source
sentences, which makes hallucination impossible by construction.

## How it works

```
 notes / PDF ──► text extraction (per page)
             ──► chunking (140-word windows, 30-word overlap, page numbers kept)
             ├─► TF-IDF index (sparse retrieval, exact terms)
             └─► embeddings ──► FAISS IndexFlatIP (dense, semantic)
 question ──► both retrievers ──► Reciprocal Rank Fusion ──► top-4 chunks
             ──► answer + citations [file, p.N] with component scores
             └─► summary · flashcards · quiz (generated from the same index)
```

| File | What it does |
|---|---|
| `rag.py` | The RAG engine: tokeniser, chunker, TF-IDF + hybrid RRF retrieval, answer generation, summary/flashcard/quiz generators |
| `embeddings.py` | Embedding providers (sentence-transformers / fastembed / hashing fallback) and the FAISS vector index with persistence |
| `app.py` | Web server + JSON API (Python standard library only) |
| `static/index.html` | Single-page UI: Ask / Summary / Flashcards / Quiz tabs |
| `data/sample_notes.md` | Sample lecture notes on RAG itself, split into 3 pages |
| `tests/test_rag.py` | Unit tests — run with `python3 -m unittest discover tests` |

## Features

- **Ask with citations** — every answer shows the source file, page, relevance
  score and the exact excerpt used.
- **Honest “not in your notes”** — if retrieval finds nothing relevant, it
  says so instead of guessing.
- **Summary** — extractive key points + key terms.
- **Flashcards** — definition cards (“What is chunking?”) and fill-in-the-blank cards.
- **Quiz** — multiple-choice cloze questions generated from your material.

## Design decisions (good viva material)

- **Why hybrid search instead of embeddings alone?** Dense embeddings
  understand paraphrases (“stop the chatbot making things up” → the
  hallucination passage) but can blur exact names, codes and technical
  terms; TF-IDF nails those but misses paraphrases. Reciprocal Rank Fusion
  combines both rankings without needing score calibration between them.
- **Why IndexFlatIP?** Vectors are L2-normalised, so inner product equals
  cosine similarity. Flat (exact) search is the right default at study-notes
  scale; IVF/HNSW approximate indexes only pay off at hundreds of thousands
  of chunks.
- **Why a hashing fallback embedder?** So the app, tests and demo run with
  no downloads. It is labelled “not semantic” everywhere it appears — the
  real providers are sentence-transformers and fastembed.
- **Why overlapping chunks?** So a key sentence sitting on a chunk boundary
  still appears whole in at least one chunk.
- **Why keep page numbers on every chunk?** Citations are what make a RAG
  answer trustworthy and checkable.
- **Why extractive answers by default?** They cannot hallucinate. The LLM
  mode trades that guarantee for fluency, constrained by a
  “answer only from the notes” prompt.

## Roadmap / upgrades

1. Cross-encoder re-ranking of the top-20 chunks before answering.
2. Persistent storage (SQLite) so documents survive restarts, with user accounts.
3. OCR for scanned notes; slide (`.pptx`) and Word (`.docx`) ingestion.
4. Evaluation harness: recall@k for retrieval, faithfulness checks for answers.
5. Deploy: any Python host works (`PORT` env var is respected).

## API

| Endpoint | Method | Body / returns |
|---|---|---|
| `/api/stats` | GET | documents, chunk count, LLM on/off |
| `/api/upload` | POST | `{name, text}` or `{name, data_base64}` for PDFs |
| `/api/sample` | POST | loads the bundled sample notes |
| `/api/ask` | POST | `{question}` → `{answer, citations[], mode}` |
| `/api/summary` | GET | `{points[], key_terms[]}` |
| `/api/flashcards` | GET | `{cards[{front, back}]}` |
| `/api/quiz` | GET | `{questions[{question, options[], answer}]}` |
| `/api/remove` | POST | `{id}` |
