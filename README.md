# StudyMate — AI Study Assistant (RAG)

**Live demo:** https://studymate-vc79.onrender.com (free tier — first
load after idle can take up to a minute to wake)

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
python3 app.py        # Windows: py app.py
# open http://localhost:8000
```

On Windows use `py` instead of `python3`, and `py -m pip ...` instead of
`pip ...`, so packages install into the Python that runs the app. Run the
commands from inside the extracted `ai-study-assistant` folder.

The app opens on a **login page**: create an account with email + password
(or Google, when configured — see below), and you get your own private
workspace. **Uploaded documents are kept in memory only and expire after
20 minutes** — they are not saved. Chats, flashcards and progress are
saved per account and never visible to other users; every `/api/*`
endpoint requires a session cookie.

Tap **“Try sample notes”** for an instant demo, or upload your own
`.txt` / `.md` notes. For PDF uploads, install the one optional dependency:

```bash
pip install pypdf
```

### Semantic embeddings + FAISS (recommended)

```bash
pip install -r requirements-embeddings.txt   # faiss-cpu + fastembed + pypdf
python3 app.py                                # Windows: py -m pip ... / py app.py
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
export GEMINI_API_KEY=...        # free tier: aistudio.google.com/apikey
# or
export OPENAI_API_KEY=sk-...
python3 app.py
```

On Render, add `GEMINI_API_KEY` under the service's Environment tab.

Retrieval stays the same; the retrieved chunks are sent to the LLM with an
instruction to answer only from the notes and cite sources. Without a key,
answers are *extractive* — composed directly from the most relevant source
sentences, which makes hallucination impossible by construction.

### Accounts + Google sign-in

Email/password accounts work out of the box (SQLite in the data directory,
PBKDF2-HMAC-SHA256 password hashes, HttpOnly session cookie). The
**Continue with Google** button appears only when both environment
variables are set:

```bash
GOOGLE_CLIENT_ID=...
GOOGLE_CLIENT_SECRET=...
```

To get those values (one-time, ~5 minutes):

1. Open [Google Cloud Console](https://console.cloud.google.com/) and
   create (or pick) a project, e.g. `StudyMate`.
2. Go to **APIs & Services → OAuth consent screen**: choose **External**,
   fill in the app name (`StudyMate`) and your email, save. While the app
   is in *Testing* mode, add your own (and friends') Google emails under
   **Test users**, or click **Publish app** so anyone can sign in.
3. Go to **APIs & Services → Credentials → Create credentials → OAuth
   client ID**, application type **Web application**, name `StudyMate web`.
4. Under **Authorized redirect URIs** add exactly:
   - `https://studymate-vc79.onrender.com/auth/google/callback` (live site)
   - `http://localhost:8000/auth/google/callback` (local testing)
5. Copy the **Client ID** and **Client secret** into the environment —
   on Render: your `studymate` service → **Environment** tab → add
   `GOOGLE_CLIENT_ID` and `GOOGLE_CLIENT_SECRET` → save (the service
   redeploys). Never commit these values to the repo.

Google accounts are matched by Google's user id, then by email, so signing
in with Google using the same email as an existing password account links
the two instead of creating a duplicate workspace.

> **Storage note:** on Render's free tier the disk is ephemeral — accounts
> and libraries reset whenever the service restarts or redeploys. For a
> real launch, add a Render persistent disk (paid) mounted at the data
> directory, or move accounts/state to Postgres.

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
| `rag.py` | The RAG engine: tokeniser, chunker, TF-IDF + hybrid RRF retrieval, query rewriting, answer modes + confidence, summary/flashcard/quiz generators |
| `embeddings.py` | Embedding providers (sentence-transformers / fastembed / hashing fallback) and the FAISS vector index with persistence |
| `rerank.py` | Cross-encoder re-ranking (sentence-transformers / fastembed / lexical cross-feature fallback) |
| `study.py` | SM-2 spaced repetition, weak-topic tracking, mock-test scoring, Anki/Markdown exports |
| `ingest.py` | DOCX/PPTX extraction (stdlib), OCR for scans/photos, YouTube lecture transcripts |
| `store.py` | Saved chats + history + progress (JSON, atomic writes) |
| `app.py` | Web server + JSON/SSE API (Python standard library only) |
| `static/index.html` | Minimal single-page UI: Ask / Summary / Flashcards / Quiz / Mock test |
| `data/sample_notes.md` | Sample lecture notes on RAG itself, split into 3 pages |
| `tests/` | Unit tests — run with `python3 -m unittest discover tests` |

## Features

- **Ask with citations** — every answer shows the source file, page, relevance
  score (TF-IDF + dense + re-rank components) and the exact excerpt used.
- **Cross-encoder re-ranking** — hybrid retrieval pulls a candidate pool, then
  a cross-encoder scores (question, chunk) pairs jointly and re-orders them.
  Neural when sentence-transformers/fastembed is installed; a clearly
  labelled lexical cross-feature scorer otherwise.
- **Chat history + follow-ups** — "explain that simpler" is rewritten into a
  standalone query using the previous question; history persists across restarts.
- **Answer modes** — Standard, Simple (ELI5), Exam answer (bullet points),
  One-liner.
- **Confidence score** — every answer carries a high/medium/low confidence
  derived from retrieval signals, with an honest "not in your notes" when
  nothing matches.
- **Streaming answers** — server-sent events stream the answer as it arrives.
- **Voice** — tap the microphone in the composer and ask by speaking
  (browser speech recognition, Indian English; Chrome/Edge), and toggle
  "Read aloud" to hear answers spoken back (speech synthesis). No API keys;
  recognition runs through the browser.
- **Saved chats** — chat history, flashcard schedule and quiz (uploaded
  documents expire after 20 minutes and are not saved)
  progress survive restarts (`studymate_data/state.json`).
- **Summary** — extractive key points + key terms, exportable as Markdown.
- **Flashcards with spaced repetition** — SM-2 scheduling (Again/Hard/Good/
  Easy), due-card ordering, Anki-compatible export.
- **Quiz + weak-topic tracker** — per-topic accuracy with "revise first"
  suggestions, persisted across sessions.
- **Mock test mode** — timed test, graded at submission with a per-topic
  breakdown and the questions you missed (with sources).
- **More ingestion** — PDF, DOCX, PPTX, TXT, Markdown, photos/scans via OCR
  (optional), and YouTube lecture transcripts from a pasted link.
- **Ask from one source** — scope questions and the summary to a single
  document or YouTube lecture ("Ask from" picker); adding a lecture scopes
  to it automatically, so you can interrogate just that video.
- **Language picker** — answers and summaries in English, Hindi, Hinglish
  (Roman-script Hindi), Bengali, Tamil, Telugu, Marathi, Gujarati, Punjabi,
  Kannada, Malayalam, Urdu, Spanish, French or German, whatever language
  the source is in. Cross-language questions work both ways (ask in English
  about a Hindi lecture, or in Hindi about English notes). Translation uses
  Google Translate's free endpoint with no API key; set
  `STUDY_MATE_TRANSLATE=off` for fully offline mode.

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
- **Why re-rank?** Bi-encoders score question and chunk independently;
  a cross-encoder reads them together and judges relevance far more
  precisely — too slow for the whole corpus, ideal for a 12-chunk pool.
- **Why SM-2?** It is the proven spaced-repetition algorithm behind Anki's
  classic scheduler: intervals grow with successful recall, reset on lapses.

## Roadmap / upgrades

1. Evaluation harness: recall@k for retrieval, faithfulness checks for answers.
2. Persistent storage for accounts/libraries (Render disk or Postgres) —
   accounts + per-user workspaces already ship; free-tier disk is ephemeral.
3. Deploy: any Python host works (`PORT` env var is respected).

## API

All `/api/*` endpoints require the session cookie (401 JSON otherwise).
Auth endpoints: `POST /auth/register`, `POST /auth/login`,
`POST /auth/logout`, `GET /auth/me`, `GET /auth/config`
(`{google_enabled}`), `GET /auth/google` → Google OAuth redirect,
`GET /auth/google/callback`.

| Endpoint | Method | Body / returns |
|---|---|---|
| `/api/stats` | GET | documents, chunk count, retrieval info, progress |
| `/api/upload` | POST | `{name, text}` or `{name, data_base64}` (PDF/DOCX/PPTX/image) |
| `/api/sample` | POST | loads the bundled sample notes |
| `/api/youtube` | POST | `{url}` → indexes the lecture transcript |
| `/api/ask` | POST | `{question, mode?, history?}` → `{answer, citations[], confidence, mode}` |
| `/api/ask/stream` | POST | same, streamed as server-sent events |
| `/api/history` | GET | persisted chat history |
| `/api/history/clear` | POST | clears chat history |
| `/api/summary` | GET | `{points[], key_terms[]}` |
| `/api/flashcards` | GET | `{cards[{id, front, back, topic, source, due}], due}` |
| `/api/flashcards/review` | POST | `{card_id, grade}` (0-5, SM-2) |
| `/api/quiz` | GET | `{questions[{question, options[], answer, topic, source}]}` |
| `/api/quiz/result` | POST | `{topic, correct}` → progress report |
| `/api/mock` | GET | timed test questions |
| `/api/mock/submit` | POST | `{questions, answers}` → score report |
| `/api/progress` | GET | per-topic accuracy + weak topics |
| `/api/export?kind=flashcards\|summary\|quiz` | GET | Anki TSV / Markdown download |
| `/api/remove` | POST | `{id}` |
