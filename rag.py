"""RAG engine: chunking, hybrid TF-IDF + dense retrieval, answers.

Runs with no API key and no third-party packages (extractive answers);
an LLM key switches answers to generated ones grounded in the chunks.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import urllib.request
from collections import Counter
from dataclasses import dataclass, field

import guardrails

STOPWORDS = set(
    """a an the and or but if then else when while of at by for with about
    against between into through during before after above below to from up
    down in out on off over under again further once here there all any both
    each few more most other some such no nor not only own same so than too
    very can will just should now is are was were be been being have has had
    having do does did doing would could shall may might must i you he she it
    we they me him her us them my your his its our their this that these those
    what which who whom how why where""".split()
)

LLM_KEYS = ("OPENAI_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY", "XAI_API_KEY")
TOKEN_RE = re.compile(r"[^\W_][\w\-']*", re.UNICODE)
SENTENCE_RE = re.compile(r"(?<=[.!?।])\s+(?=[A-Z0-9ऀ-ॿঀ-৿஀-௿ఀ-౿])")


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    parts = SENTENCE_RE.split(text)
    return [p.strip() for p in parts if len(p.strip()) > 15]


@dataclass
class Chunk:
    doc_id: str
    doc_name: str
    page: int
    index: int
    text: str

    @property
    def citation(self) -> str:
        return f"{self.doc_name}, p.{self.page}"


@dataclass
class Document:
    doc_id: str
    name: str
    pages: list[str]  # one string per page (txt/md files count as page 1)
    chunks: list[Chunk] = field(default_factory=list)


def chunk_document(doc: Document, chunk_words: int = 140, overlap_words: int = 30) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page_no, page_text in enumerate(doc.pages, start=1):
        words = page_text.split()
        if not words:
            continue
        step = max(1, chunk_words - overlap_words)
        for start in range(0, len(words), step):
            window = words[start : start + chunk_words]
            if len(window) < 12 and chunks and chunks[-1].page == page_no:
                chunks[-1].text += " " + " ".join(window)
                break
            chunks.append(
                Chunk(doc.doc_id, doc.name, page_no, len(chunks), " ".join(window))
            )
            if start + chunk_words >= len(words):
                break
    doc.chunks = chunks
    return chunks


class TfidfIndex:

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        doc_freq: Counter[str] = Counter()
        tokenized = []
        for chunk in chunks:
            tokens = tokenize(chunk.text)
            tokenized.append(tokens)
            doc_freq.update(set(tokens))
        n = max(1, len(chunks))
        self.idf = {t: math.log((n + 1) / (df + 1)) + 1.0 for t, df in doc_freq.items()}
        self.vectors = [self._vectorize(tokens) for tokens in tokenized]

    def _vectorize(self, tokens: list[str]) -> dict[str, float]:
        if not tokens:
            return {}
        counts = Counter(tokens)
        vec = {
            t: (1 + math.log(c)) * self.idf.get(t, math.log(len(self.chunks) + 1) + 1.0)
            for t, c in counts.items()
        }
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def search(self, query: str, top_k: int = 4) -> list[tuple[Chunk, float]]:
        qvec = self._vectorize(tokenize(query))
        if not qvec:
            return []
        scored = []
        for chunk, vec in zip(self.chunks, self.vectors):
            score = sum(qvec[t] * vec.get(t, 0.0) for t in qvec)
            if score > 0:
                scored.append((chunk, score))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]


class HybridIndex:
    """TF-IDF (sparse) + dense embeddings in FAISS, fused with RRF.

    Each hit is (chunk, fused_score_0_to_1, {tfidf, dense} component scores).
    """

    def __init__(self, chunks: list[Chunk], embedder=None, reranker="auto"):
        from embeddings import VectorIndex, get_embedder
        from rerank import get_reranker

        self.chunks = chunks
        self.tfidf = TfidfIndex(chunks)
        self.embedder = embedder if embedder is not None else get_embedder()
        self.dense = None
        self.reranker = get_reranker() if reranker == "auto" else reranker
        if self.embedder:
            # Embedding every chunk is the slow part. TF-IDF search
            # works immediately; dense vectors build in the
            # background and join search when ready.
            import threading
            def _build_dense():
                try:
                    self.dense = VectorIndex(chunks, self.embedder)
                except Exception:
                    self.dense = None
            threading.Thread(target=_build_dense, daemon=True).start()

    @property
    def backend(self) -> str:
        return self.dense.backend if self.dense else "tfidf-only"

    def search(self, query: str, top_k: int = 4, pool: int = 12):
        fused: dict[int, dict] = {}

        def add(hits, component: str):
            for rank, (chunk, score) in enumerate(hits, start=1):
                entry = fused.setdefault(id(chunk), {
                    "chunk": chunk, "rrf": 0.0, "tfidf": 0.0, "dense": 0.0})
                entry["rrf"] += 1.0 / (60 + rank)
                entry[component] = max(entry[component], float(score))

        add(self.tfidf.search(query, top_k=pool), "tfidf")
        if self.dense:
            add(self.dense.search(query, top_k=pool), "dense")

        ranked = sorted(fused.values(), key=lambda e: e["rrf"], reverse=True)
        # Normalise RRF (max = 2/61 with both retrievers) to a 0..1 score.
        scale = 61.0 / (2 if self.dense else 1)
        candidates = [
            (e["chunk"], min(1.0, e["rrf"] * scale),
             {"tfidf": round(e["tfidf"], 3), "dense": round(e["dense"], 3),
              "rerank": None})
            for e in ranked[:pool]
        ]
        if self.reranker and len(candidates) > 1:
            try:
                scores = self.reranker.score(
                    query, [c.text for c, _s, _d in candidates])
                blended = []
                for (chunk, fused_score, details), rerank_score in zip(candidates, scores):
                    details = {**details, "rerank": round(float(rerank_score), 3)}
                    blended.append((chunk,
                                    0.45 * fused_score + 0.55 * float(rerank_score),
                                    details))
                blended.sort(key=lambda hit: hit[1], reverse=True)
                candidates = blended
            except Exception:
                pass  # re-ranking is an enhancement, never a hard dependency
        return candidates[:top_k]


def key_terms(text: str, limit: int = 30) -> list[str]:
    phrases = re.findall(r"\b(?:[A-Z][a-z]+(?: [A-Z][a-z]+)+)\b", text)
    counts = Counter(p for p in phrases if p.lower() not in STOPWORDS)
    singles = Counter(t for t in tokenize(text) if len(t) > 4)
    ranked = [p for p, _ in counts.most_common(limit)]
    seen = {r.lower() for r in ranked}
    for term, _ in singles.most_common(limit * 2):
        if term not in seen:
            ranked.append(term)
            seen.add(term)
        if len(ranked) >= limit:
            break
    return ranked[:limit]


class StudyAssistant:
    def __init__(self, embedder=None, reranker="auto"):
        self.documents: dict[str, Document] = {}
        self.index: HybridIndex | None = None
        self._embedder = embedder  # None = auto-detect on first rebuild
        self._reranker = reranker
        self._counter = 0
        self._route = "big"
        self._last_model = None

    def add_document(self, name: str, pages: list[str]) -> Document:
        # Drop Markdown heading lines so they never leak into answers/quizzes.
        pages = [re.sub(r"(?m)^#{1,6}\s+.*$", "", page) for page in pages]
        self._counter += 1
        doc = Document(doc_id=f"doc-{self._counter}", name=name, pages=pages)
        chunk_document(doc)
        self.documents[doc.doc_id] = doc
        self._rebuild()
        return doc

    def remove_document(self, doc_id: str) -> bool:
        if self.documents.pop(doc_id, None) is None:
            return False
        self._rebuild()
        return True

    def _rebuild(self) -> None:
        chunks = [c for doc in self.documents.values() for c in doc.chunks]
        if not chunks:
            self.index = None
            return
        self.index = HybridIndex(chunks, embedder=self._embedder,
                                 reranker=self._reranker)
        self._embedder = self.index.embedder
        self._reranker = self.index.reranker

    def stats(self) -> dict:
        return {
            "documents": [
                {
                    "id": d.doc_id,
                    "name": d.name,
                    "pages": len(d.pages),
                    "chunks": len(d.chunks),
                    "words": sum(len(p.split()) for p in d.pages),
                }
                for d in self.documents.values()
            ],
            "total_chunks": sum(len(d.chunks) for d in self.documents.values()),
            "llm_enabled": any(os.environ.get(k) for k in LLM_KEYS),
            "retrieval": self._retrieval_info(),
        }

    def _retrieval_info(self) -> dict:
        if not self.index:
            return {"mode": "empty"}
        embedder = self.index.embedder
        return {
            "mode": "hybrid (TF-IDF + dense, RRF)" if self.index.embedder else "tfidf-only",
            "embedder": embedder.name if embedder else None,
            "semantic_embeddings": bool(getattr(embedder, "semantic", False)),
            "embedding_dim": getattr(embedder, "dim", None),
            "vector_backend": self.index.backend,
            "reranker": getattr(self.index.reranker, "name", None),
            "neural_reranker": bool(getattr(self.index.reranker, "neural", False)),
        }

    FOLLOW_UP_RE = re.compile(
        r"\b(it|that|this|they|them|those|these|its|their|same|more|"
        r"simpler|example|again|else|above|previous)\b", re.IGNORECASE)
    ANSWER_MODES = ("standard", "eli5", "exam", "oneliner")

    def rewrite_query(self, question: str, history: list[dict] | None) -> str:
        history = history or []
        previous = [h["content"] for h in history
                    if h.get("role") == "user" and h.get("content")]
        if not previous:
            return question
        is_follow_up = (len(question.split()) <= 6
                        or bool(self.FOLLOW_UP_RE.search(question)))
        if not is_follow_up:
            return question
        context_terms = " ".join(key_terms(previous[-1], limit=6))
        return f"{previous[-1]} {context_terms} {question}".strip()

    # Questions about the material as a whole ("summarise this",
    # "what's in my notes?") have no keywords to retrieve with, so
    # they are answered from the summary/key-terms machinery instead
    # of failing the retrieval confidence check.
    _SUMMARY_INTENT = re.compile(
        r"\b(summar\w*|overview|gist|main points?|key points?|"
        r"what (is|are) (this|it)( (document|transcript|video|lecture|"
        r"notes?|file|pdf))? (about|saying)|"
        r"what (is|are) the (document|transcript|video|lecture|notes?|"
        r"file|pdf) (about|saying)|what('s| is) in (my|the|this)|"
        r"what (do |did )?you find|tell me about (this|the|my)|"
        r"what('s| is) inside|what (does|do) (it|this|the \w+) (contain|cover)|"
        r"(contents?|topics?) (of|in|covered)|what topics|"
        r"tell me what('s| is)|"
        r"explain (this|the) (document|transcript|video|lecture|notes?|file)|"
        r"सारांश|समझाओ|बताओ)\b", re.IGNORECASE)
    _GREETING = re.compile(
        r"^\s*(hi|hello|hey|namaste|नमस्ते)\b[^?]*$|"
        r"\b(can you (read|hear|see)|are you there)\b", re.IGNORECASE)

    @staticmethod
    def _summary_intent_score(question: str) -> int:
        """Token-scored whole-document intent, so phrasing variations
        ("give me the crux", "what all is covered here") route to the
        summary without enumerating every regex."""
        words = set(re.findall(r"[a-z]+", question.lower()))
        summary_words = {"summary", "summarize", "summarise", "overview",
                         "gist", "crux", "brief", "inside", "contents",
                         "content", "topics", "covered", "covers",
                         "about", "explain", "describe", "tell"}
        doc_words = {"it", "this", "document", "notes", "transcript",
                     "video", "lecture", "file", "pdf", "here", "inside"}
        score = 0
        if words & summary_words:
            score += 1
        if words & doc_words:
            score += 1
        if len(tokenize(question)) <= 2 and words & summary_words:
            score += 1
        return score

    def _intent_answer(self, question: str, lang: str,
                       source_id: str | None, mode: str, on_token=None) -> dict | None:
        import translate as tr

        docs = [d for d in self.documents.values()
                if not source_id or d.doc_id == source_id]
        if not docs:
            return None
        names = ", ".join(d.name for d in docs)
        if self._GREETING.search(question) and len(question.split()) <= 8:
            answer = (f"Yes — I've read {names}. "
                      "Ask me anything about it, or ask for a summary.")
            kind = "greeting"
        elif self._SUMMARY_INTENT.search(question) or \
                self._summary_intent_score(question) >= 2:
            # Whole-document question: let the LLM actually read the
            # material and answer like a person, not dump raw points.
            chunks = [c for d in docs for c in d.chunks]
            if not chunks:
                return None
            step = max(1, len(chunks) // 14)
            sample = chunks[::step][:14]
            hits = [(c, 0.0, {}) for c in sample]
            try:
                answer = self._llm_answer(question, hits, mode=mode, on_token=on_token)
            except Exception as exc:
                print(f"LLM summary failed: {exc}", flush=True)
                summary = self.summary(lang="original", source_id=source_id)
                if not summary["points"]:
                    return None
                points = summary["points"][:3] if mode == "oneliner" \
                    else summary["points"]
                answer = (f"Here's the gist of {names}:\n"
                          + "\n".join(f"• {p}" for p in points))
            kind = "summary-intent"
        else:
            return None
        translated = False
        if lang and lang != "original":
            answer, translated = tr.translate(answer, lang)
        return {"answer": answer, "citations": [], "mode": kind,
                "confidence": {"score": 1.0, "level": "high",
                               "note": "Answered from the whole document."},
                "answer_mode": mode, "lang": lang,
                "source_id": source_id, "translated": translated,
                "rewritten_query": None}

    def ask(self, question: str, top_k: int = 8,
            history: list[dict] | None = None, mode: str = "standard",
            lang: str = "original", source_id: str | None = None,
            on_token=None, user_name: str = "",
            user_profile: dict | None = None,
            user_memory: str = "") -> dict:
        """Classify, check the cache, answer, redact. Greetings and
        identity questions never reach the LLM."""
        import time as _time
        started = _time.time()
        # The user's own words beat the language picker: asking for
        # Hinglish, or writing Hindi in Roman letters, must never
        # produce a Devanagari answer.
        if guardrails.wants_hinglish(question, history):
            lang = "hinglish"
        label = guardrails.classify(question)
        guardrails.METRICS.incr(f"classify.{label}")
        canned = {"identity": guardrails.STUDYMATE_SUMMARY,
                  "owner": guardrails.OWNER_ANSWER,
                  "naman": guardrails.NAMAN_ANSWER,
                  "greeting": guardrails.GREETING_ANSWER,
                  "chat": guardrails.chat_answer(question),
                  "jailbreak": guardrails.JAILBREAK_ANSWER}.get(label)
        if canned is not None:
            if on_token:
                for word in canned.split(" "):
                    on_token(word + " ")
            result = {"answer": canned, "citations": [], "mode": label,
                      "confidence": None, "answer_mode": "guardrail",
                      "image": None}
            self._observe(label, started, cache="bypass", model=None)
            return result
        prof = user_profile or {}
        scope = "|".join([mode, lang, source_id or "",
                          prof.get("name", ""), prof.get("college", ""),
                          prof.get("course", ""), prof.get("year", ""),
                          str(hash(user_memory)) if user_memory else "",
                          ",".join(sorted(
                              f"{d.doc_id}:{len(d.pages)}"
                              for d in self.documents.values()))])
        if not history:
            cached = guardrails.CACHE.get(question, scope)
            if cached is not None:
                guardrails.METRICS.incr("cache.hit")
                if on_token:
                    on_token(cached.get("answer", ""))
                self._observe(label, started, cache="hit", model=None)
                return cached
            guardrails.METRICS.incr("cache.miss")
        self._route = "small" if label == "simple" else "big"
        kwargs = dict(top_k=top_k, history=history, mode=mode, lang=lang,
                      source_id=source_id, on_token=on_token,
                      user_name=user_name, user_profile=user_profile,
                      user_memory=user_memory)
        result = self._ask_inner(question, **kwargs)
        if self._route == "small" and result.get("mode") in (
                "empty", "no-match"):
            # Small model failed (e.g. retired on the free tier):
            # retry once on the big model instead of a dead end.
            guardrails.METRICS.incr("model.small_retry_big")
            self._route = "big"
            result = self._ask_inner(question, **kwargs)
        if lang == "hinglish" and any(
                "\u0900" <= ch <= "\u097f"
                for ch in result.get("answer", "")):
            import translate as tr
            result = {**result,
                      "answer": tr.to_hinglish(result["answer"])}
        answer, redactions = guardrails.redact(result.get("answer", ""))
        if redactions:
            guardrails.METRICS.incr("pii.redacted", redactions)
            result = {**result, "answer": answer}
        if not history and result.get("mode") in ("llm", "general"):
            guardrails.CACHE.put(question, scope, result)
        self._observe(label, started, cache="miss",
                      model=self._last_model)
        return result

    @staticmethod
    def _observe(label, started, cache, model):
        import time as _time
        guardrails.METRICS.observe({
            "label": label, "cache": cache, "model": model,
            "latency_ms": round((_time.time() - started) * 1000, 1)})

    def _ask_inner(self, question: str, top_k: int = 8,
            history: list[dict] | None = None, mode: str = "standard",
            lang: str = "original", source_id: str | None = None,
            on_token=None, user_name: str = "",
            user_profile: dict | None = None,
            user_memory: str = "") -> dict:
        """Answer a question, optionally scoped to one source document
        (e.g. a single YouTube lecture) and translated into `lang`."""
        import translate as tr

        mode = mode if mode in self.ANSWER_MODES else "standard"
        personal = self._personal_answer(
            question, user_name, on_token, user_profile)
        if personal:
            return personal
        if not self.index:
            # General questions deserve the big model: the small one
            # sometimes refuses harmless topics (e.g. a misspelled
            # movie name) instead of answering.
            self._route = "big"
            general = self._general_answer(
                question, mode, on_token, user_profile, user_memory,
                history)
            if general:
                return general
            return {"answer": "Ask me anything — or upload notes and "
                              "I'll answer from them.",
                    "citations": [], "mode": "empty", "confidence": None,
                    "answer_mode": mode}
        intent = self._intent_answer(question, lang=lang,
                                     source_id=source_id, mode=mode,
                                     on_token=on_token)
        if intent is not None:
            return intent
        search_query = self.rewrite_query(question, history)
        # Hinglish question words carry no retrieval signal against
        # English notes; drop them so content words dominate.
        search_query = re.sub(
            r"\b(kaisa|kaisi|kaise|kya|hai|tha|thi|the|batao|samjhao|"
            r"kyun|kyu|kab|kahan|kaun|mera|meri|mujhe|u|ur)\b",
            " ", search_query, flags=re.I).strip() or search_query
        # Cross-language questions: a Hindi question over English notes
        # (or the reverse) retrieves far better translated to English,
        # since the dense embedder is English-first. TF-IDF still sees
        # the original terms via the combined query.
        if tr.detect_script(search_query) != "en":
            english, done = tr.translate(search_query, "en")
            if done:
                search_query = f"{search_query} {english}"
        # Reverse direction: English question, Hindi lecture. Translate
        # the question into the source document's language so TF-IDF
        # terms actually overlap with the transcript.
        scope_docs = [d for d in self.documents.values()
                      if not source_id or d.doc_id == source_id]
        if scope_docs:
            doc_lang = tr.detect_script(
                " ".join(p for d in scope_docs for p in d.pages)[:2000])
            if doc_lang != "en" and tr.detect_script(question) == "en":
                local, done = tr.translate(question, doc_lang)
                if done:
                    search_query = f"{search_query} {local}"
        pool = 60 if source_id else max(12, top_k * 3)
        hits = self.index.search(search_query, top_k=max(top_k, pool),
                                 pool=pool)
        if source_id:
            hits = [h for h in hits if h[0].doc_id == source_id][:top_k]
        else:
            hits = hits[:top_k]
        # Weak but real signal still answers, labelled low confidence;
        # only near-zero overlap gets the no-match reply.
        dense_threshold = getattr(self.index.embedder,
                                  "dense_threshold", 0.30)
        confident = hits and (
            hits[0][2]["tfidf"] >= 0.05
            or hits[0][2]["dense"] >= dense_threshold)
        semantic = bool(getattr(self.index.embedder, "semantic", False))
        best_effort = hits and not confident and (
            hits[0][2]["tfidf"] >= 0.03
            or (semantic
                and hits[0][2]["dense"] >= dense_threshold * 0.82))
        if best_effort:
            confident = True  # answer, labelled low by _confidence()
        if not confident:
            # "What's inside it?" style questions slipped past the
            # intent regex; answer with the summary.
            if len(tokenize(question)) <= 1 or re.search(
                    r"\b(inside|contents?|topics?)\b", question, re.I):
                summary = self.summary(lang=lang, source_id=source_id)
                if summary["points"]:
                    names = ", ".join(
                        d.name for d in self.documents.values()
                        if not source_id or d.doc_id == source_id)
                    return {
                        "answer": f"Here's what's inside {names}:\n"
                                  + "\n".join(f"• {p}"
                                              for p in summary["points"])
                                  + ("\nKey terms: " + ", ".join(
                                      summary["key_terms"][:8])
                                     if summary["key_terms"] else ""),
                        "citations": [], "mode": "summary-fallback",
                        "confidence": {"score": 0.8, "level": "medium",
                                       "note": "Whole-document summary."},
                        "answer_mode": mode, "lang": lang,
                        "source_id": source_id,
                        "translated": summary["translated"],
                        "rewritten_query": None}
            general = self._general_answer(
                question, mode, on_token, user_profile, user_memory,
                history)
            if general:
                return general
            return {
                "answer": "I couldn't find that in your notes. Try rephrasing "
                          "with a keyword from the document, or ask me for "
                          "a summary of it.",
                "citations": [],
                "mode": "no-match",
                "confidence": {"score": 0.0, "level": "none",
                               "note": "No chunk in your notes matched this question."},
                "answer_mode": mode,
                "rewritten_query": search_query if search_query != question else None,
            }
        citations = [
            {"source": chunk.citation, "score": round(score, 3),
             "tfidf_score": details["tfidf"], "dense_score": details["dense"],
             "rerank_score": details.get("rerank"),
             "excerpt": chunk.text[:280] + ("…" if len(chunk.text) > 280 else "")}
            for chunk, score, details in hits
        ]
        confidence = self._confidence(hits)
        result = {"citations": citations, "confidence": confidence,
                  "answer_mode": mode, "lang": lang,
                  "source_id": source_id,
                  "rewritten_query": search_query if search_query != question else None}
        answer, answer_mode = None, "extractive"
        if any(os.environ.get(k) for k in LLM_KEYS):
            try:
                answer = self._llm_answer(question, hits, history=history,
                                          mode=mode, on_token=on_token)
                answer_mode = "llm"
            except Exception as exc:
                # Never fail silently: log it, retry once without
                # streaming, and only then fall back to extractive.
                print(f"LLM answer failed: {type(exc).__name__}: {exc}",
                      flush=True)
                try:
                    answer = self._llm_answer(
                        question, hits, history=history, mode=mode,
                        user_profile=user_profile,
                        user_memory=user_memory)
                    answer_mode = "llm"
                    if on_token and answer:
                        on_token(answer)
                except Exception as exc2:
                    print(f"LLM retry failed: {type(exc2).__name__}: {exc2}",
                          flush=True)
                    answer = None
        if not answer or not answer.strip():
            # Empty LLM output is a failure, not an answer.
            answer = self._extractive_answer(search_query, hits, mode=mode)
            answer_mode = "extractive"
        translated = False
        if lang and lang != "original":
            answer, translated = tr.translate(answer, lang)
        return {**result, "answer": answer, "mode": answer_mode,
                "translated": translated,
                "image": self._topic_image(question)}

    def _confidence(self, hits) -> dict:
        _chunk, fused, details = hits[0]
        dense_threshold = getattr(self.index.embedder, "dense_threshold", 0.30)
        signals = [fused,
                   min(1.0, details["tfidf"] / 0.35),
                   min(1.0, details["dense"] / max(dense_threshold * 1.6, 0.01))]
        if details.get("rerank") is not None:
            signals.append(details["rerank"])
        score = round(sum(signals) / len(signals), 3)
        if score >= 0.65:
            level, note = "high", "Strong match in your notes."
        elif score >= 0.4:
            level, note = "medium", "Reasonable match — check the citations."
        else:
            level, note = "low", "Weak match — your notes may barely cover this."
        return {"score": score, "level": level, "note": note}

    def _extractive_answer(self, question: str, hits, mode: str = "standard") -> str:
        """Extractive answer: source sentences only, nothing generated."""
        q_terms = set(tokenize(question))
        sentences = [
            (chunk, chunk_score, sentence)
            for chunk, chunk_score, _details in hits
            for sentence in split_sentences(chunk.text)
            if sentence[:1].isupper() and sentence[-1] in ".!?"
        ]
        candidates: list[tuple[float, str, Chunk]] = []
        embedder = getattr(self.index, "embedder", None)
        if embedder is not None and getattr(embedder, "semantic", False) and sentences:
            # Rank sentences semantically, so paraphrased questions still
            # surface the right source sentence.
            vectors = embedder.encode([s for _, _, s in sentences])
            encode_query = getattr(embedder, "encode_query", None)
            q_vec = (encode_query(question) if encode_query
                     else embedder.encode([question])[0])
            for (chunk, chunk_score, sentence), vec in zip(sentences, vectors):
                cosine = sum(q * v for q, v in zip(q_vec, vec))
                candidates.append((0.3 * chunk_score + cosine, sentence, chunk))
        else:
            for chunk, chunk_score, sentence in sentences:
                overlap = len(q_terms & set(tokenize(sentence)))
                if overlap:
                    candidates.append((chunk_score + overlap / max(1, len(q_terms)),
                                       sentence, chunk))
        candidates.sort(key=lambda c: c[0], reverse=True)
        chosen, seen = [], set()
        for _, sentence, chunk in candidates:
            # Skip near-duplicates from overlapping chunks.
            key = sentence[:60].lower()
            if key in seen or any(key in s or s in key for s in seen):
                continue
            seen.add(key)
            chosen.append(f"{sentence} [{chunk.citation}]")
            if len(chosen) >= {"oneliner": 1, "eli5": 2}.get(mode, 4):
                break
        if chosen:
            if mode == "exam":
                return "\n".join(f"- {point}" for point in chosen)
            if mode == "eli5":
                return "In simple terms: " + " ".join(chosen)
            return " ".join(chosen)
        # Semantic hit with no shared keywords: lead with the top chunk's
        # opening sentences rather than failing.
        best = hits[0][0]
        sentences = [s for s in split_sentences(best.text)
                     if s[:1].isupper() and s[-1] in ".!?"][:2]
        return " ".join(f"{s} [{best.citation}]" for s in sentences) or best.text[:400]

    MODE_INSTRUCTIONS = {
        "standard": "Answer clearly and completely.",
        "eli5": "Explain it very simply, as if to a beginner, in a few short sentences.",
        "exam": "Write a structured exam-style answer with bullet points, "
                "as if for a 5-mark question.",
        "oneliner": "Answer in exactly one sentence.",
    }

    YEAR_LABELS = {"1": "1st year", "2": "2nd year", "3": "3rd year",
                   "4": "4th year", "PG": "postgraduate"}

    @staticmethod
    def _profile_context(profile) -> str:
        if not profile:
            return ""
        bits = []
        if profile.get("name"):
            bits.append(f"their name is {profile['name']}")
        if profile.get("course"):
            bits.append(f"they study {profile['course']}")
        year = StudyAssistant.YEAR_LABELS.get(str(profile.get("year") or ""))
        if year:
            bits.append(f"they are in {year}")
        if profile.get("college"):
            bits.append(f"at {profile['college']}")
        if not bits:
            return ""
        return (" About this student: " + ", ".join(bits) + ". "
                "Tailor examples and depth to their course and year "
                "when it helps, and use their name occasionally, "
                "not in every answer. Do not recite their profile "
                "unless they ask about it.")

    def _general_answer(self, question, mode="standard", on_token=None,
                        user_profile=None, user_memory="",
                        history=None):
        class _C:  # minimal chunk-like for _llm_answer context
            citation = "general knowledge"
            text = ""
        try:
            answer = self._llm_answer(
                question + " (IMPORTANT: ignore the notes-only rule "
                "for this question. Answer fully from your general "
                "knowledge, beautifully and precisely, like a great "
                "teacher. Do NOT mention notes, PDFs, or that "
                "anything is missing — just give the answer. Interpret misspellings charitably (e.g. a misspelled movie or topic name means that movie/topic), and use the conversation history for follow-ups like 'why'.)",
                [(_C(), 0.0, {})], history=history, mode=mode,
                on_token=on_token, user_profile=user_profile,
                user_memory=user_memory)
        except Exception:
            return None
        return {"answer": answer, "citations": [], "mode": "general",
                "confidence": None, "answer_mode": mode,
                "image": self._topic_image(question)}

    def _personal_answer(self, question, user_name, on_token,
                         user_profile=None):
        q = question.lower()
        profile = user_profile or {}
        name = user_name or profile.get("name") or ""
        answer = None
        if name and any(p in q for p in (
                "my name", "mera naam", "who am i",
                "main kaun", "me kaun")):
            answer = (f"Your name is {name}. You're logged in "
                      f"to StudyMate as {name}, so I remember "
                      "you across chats.")
        elif any(p in q for p in (
                "my college", "mera college", "which college",
                "my course", "mera course", "what do i study",
                "my year", "which year am i", "my profile",
                "mere baare me", "about me")):
            bits = []
            if name:
                bits.append(f"you're {name}")
            if profile.get("course"):
                bits.append(f"studying {profile['course']}")
            year = self.YEAR_LABELS.get(str(profile.get("year") or ""))
            if year:
                bits.append(f"in {year}")
            if profile.get("college"):
                bits.append(f"at {profile['college']}")
            if len(bits) > 1:
                answer = ("From your StudyMate profile: "
                          + ", ".join(bits) + ". I use this to tailor "
                          "examples and depth to your course and year.")
            else:
                answer = ("Your profile isn't filled in yet, so I "
                          "only know your name. Tap your avatar at "
                          "the top and fill in your college, course "
                          "and year — then I'll tailor answers to you.")
        if answer is None:
            return None
        if on_token:
            for word in answer.split(" "):
                on_token(word + " ")
        return {"answer": answer, "citations": [],
                "mode": "personal", "confidence": None,
                "answer_mode": "standard", "image": None}

    @staticmethod
    def _wants_image(question: str) -> bool:
        # Photos only when the student actually asks for one.
        return bool(re.search(
            r"\b(image|photo|picture|diagram|figure|drawing|tasveer|"
            r"photo dikha|image dikha|dikhao|show me)\b",
            question.lower()))

    def _topic_image(self, question: str):
        if not self._wants_image(question):
            return None
        import urllib.parse
        q = re.sub(r"\b(tell me about|tell me|give me|what is|who is|"
                   r"explain|describe|something|anything|information|"
                   r"details|please|batao|kya hai|ke baare me|about|"
                   r"the|a|an|of|in|pm|prime minister)\b", " ",
                   question, flags=re.I)
        q = re.sub(r"\s+", " ", q).strip(" ?.")
        if "prime minister" in question.lower() or " pm " in \
                f" {question.lower()} ":
            q = "Narendra Modi"
        if q.lower() == "mars":
            q = "Mars planet"
        if len(q) < 4 or len(q.split()) > 6:
            return None
        try:
            url = ("https://en.wikipedia.org/w/api.php?action=query"
                   "&generator=search&gsrsearch=" + urllib.parse.quote(q) +
                   "&gsrlimit=5&prop=pageimages&piprop=original"
                   "&format=json")
            req = urllib.request.Request(
                url, headers={"User-Agent": "StudyMate/1.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read())
            pages = (data.get("query") or {}).get("pages") or {}
            qwords = {w.lower() for w in q.split() if len(w) > 2}
            # Wikipedia returns pages keyed by pageid, not in search
            # rank order; "index" carries the rank. Without sorting,
            # a lower-ranked match (e.g. Bruno Mars) can win.
            ranked = sorted(pages.values(),
                            key=lambda p: p.get("index", 999))
            for page in ranked:
                img = (page.get("original") or {}).get("source")
                title = page.get("title", "")
                if img and qwords & {w.lower().strip('(),')
                                     for w in title.split()}:
                    return {"url": img, "title": title}
        except Exception:
            pass
        return None

    @staticmethod
    def _length_instruction(question: str) -> str:
        q = question.lower()
        m = re.search(r"\b(?:in|within|under)\s+(\d+|one|two|three|four|five)"
                      r"\s+(lines?|sentences?|words?)\b", q)
        if m:
            return (f" LENGTH RULE: the student asked for the answer "
                    f"in {m.group(1)} {m.group(2)}. Obey strictly — "
                    f"at most {m.group(1)} {m.group(2)}, nothing "
                    f"more, no intro or conclusion.")
        if re.search(r"\b(one[- ]liner|in short|briefly|short answer|"
                     r"short me|chhota sa|summary|summarise|summarize|"
                     r"summarised|tl;?dr)\b", q):
            return (" LENGTH RULE: the student wants it short. "
                    "Answer in at most 3-4 short lines. No headings, "
                    "no long paragraphs.")
        if re.search(r"\b(yes or no|feasible|possible or not|"
                     r"can i|should i|is it (?:good|worth|possible|"
                     r"feasible|right|okay|ok))\b", q):
            return (" LENGTH RULE: this is a yes/no style question. "
                    "Start with a clear Yes or No (or the direct "
                    "verdict), then at most 2 short lines of reason. "
                    "Do not write paragraphs.")
        if len(q.split()) <= 6:
            return (" LENGTH RULE: this is a simple, short question. "
                    "Answer directly in a few lines unless it truly "
                    "needs more. Do not pad.")
        return ""

    def _llm_answer(self, question: str, hits, history=None, mode: str = "standard", on_token=None, user_profile=None,
                    user_memory="") -> str:
        context = "\n\n".join(f"[{c.citation}]\n{c.text}" for c, _, _d in hits)
        messages = [
            {"role": "system",
             "content": guardrails.SYSTEM_PROMPT
                        + "Answer from the "
                        "student's own notes, provided below. Read them "
                        "and answer the question directly, in your own "
                        "words, the way a good teacher would explain it. "
                        "Synthesise across the notes; do NOT copy chunks "
                        "or list raw points from the document unless the "
                        "student explicitly asks where something is "
                        "written or asks for points. Write flowing, "
                        "readable prose with short paragraphs. Answer "
                        "ONLY from the notes — if they don't contain the "
                        "answer, say so plainly. Do NOT put citations "
                        "like [file, p.2] inside the answer — sources "
                        "are shown separately below it. Format beautifully: "
                        "short paragraphs, **bold** key terms, and "
                        "simple - bullet lists where they help. "
                        + self.MODE_INSTRUCTIONS.get(mode, "")
                        + self._profile_context(user_profile)
                        + ((" " + user_memory) if user_memory else "")
                        + self._length_instruction(question)
                        + (" LANGUAGE RULE: the student writes Hindi "
                           "in Roman letters or asked for Hinglish. "
                           "Reply in Roman Hinglish only. Use zero "
                           "Devanagari characters."
                           if guardrails.wants_hinglish(
                               question, history) else "")},
        ]
        for turn in (history or [])[-6:]:
            if turn.get("role") in ("user", "assistant") and turn.get("content"):
                messages.append({"role": turn["role"], "content": turn["content"]})
        messages.append(
            {"role": "user", "content": f"Notes:\n{context}\n\nQuestion: {question}"})
        if os.environ.get("GEMINI_API_KEY"):
            model = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
            prompt = "\n\n".join(
                f"{m['role']}: {m['content']}" for m in messages)
            payload = {"contents": [{"parts": [{"text": prompt}]}],
                       "generationConfig": {"temperature": 0.2}}
            req = urllib.request.Request(
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model}:generateContent",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json",
                         "x-goog-api-key": os.environ["GEMINI_API_KEY"]})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read())
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()
        # OpenAI-compatible providers, first key found wins.
        # Groq retired llama-3.3-70b-versatile on 2026-08-16; a retired
        # model ID fails every call and answers fall back to extractive.
        providers = [
            ("GROQ_API_KEY", "https://api.groq.com/openai/v1/chat/completions",
             "openai/gpt-oss-120b"),
            ("XAI_API_KEY", "https://api.x.ai/v1/chat/completions",
             "grok-3-mini"),
            ("OPENAI_API_KEY", "https://api.openai.com/v1/chat/completions",
             "gpt-4o-mini"),
        ]
        key_name, url, default_model = next(
            p for p in providers if os.environ.get(p[0]))
        routed = default_model
        if self._route == "small":
            # Only Groq has a distinct small model; others reuse default.
            routed = os.environ.get("LLM_MODEL_SMALL") or (
                "openai/gpt-oss-20b" if key_name == "GROQ_API_KEY"
                else default_model)
        payload = {
            "model": os.environ.get("LLM_MODEL")
                     or os.environ.get("OPENAI_MODEL", routed),
            "messages": messages,
            "temperature": 0.2,
            "stream": bool(on_token),
        }
        self._last_model = payload["model"]
        guardrails.METRICS.incr(f"model.{payload['model']}")
        if payload["model"].startswith("openai/gpt-oss"):
            # Reasoning model: keep thinking short so answers start
            # fast and reasoning tokens don't eat the output budget.
            payload["reasoning_effort"] = "low"
            payload["max_tokens"] = 2048
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json",
                     "User-Agent": "StudyMate/1.0",
                     "Authorization": f"Bearer {os.environ[key_name]}"},
        )
        if on_token:
            parts = []
            with urllib.request.urlopen(req, timeout=60) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", "ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        delta = json.loads(data_str)["choices"][0] \
                            .get("delta", {}).get("content") or ""
                    except Exception:
                        continue
                    if delta:
                        parts.append(delta)
                        on_token(delta)
            text = "".join(parts).strip()
            if not text:
                raise RuntimeError('empty LLM answer')
            return text
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read())
        return data["choices"][0]["message"]["content"].strip()

    # -- study tools ---------------------------------------------------------
    def _all_text(self) -> str:
        return "\n".join(p for d in self.documents.values() for p in d.pages)

    def _sentences_with_source(self) -> list[tuple[str, str]]:
        pairs = []
        for doc in self.documents.values():
            for page_no, page in enumerate(doc.pages, start=1):
                for sentence in split_sentences(page):
                    pairs.append((sentence, f"{doc.name}, p.{page_no}"))
        return pairs

    def summary(self, max_points: int = 8, lang: str = "original",
                source_id: str | None = None) -> dict:
        """Extractive summary, optionally of one source only (e.g. a
        YouTube lecture) and translated into `lang`."""
        import translate as tr

        docs = [d for d in self.documents.values()
                if not source_id or d.doc_id == source_id]
        if not docs:
            return {"points": [], "key_terms": [], "lang": lang,
                    "translated": False}
        text = "\n".join(p for d in docs for p in d.pages)
        sentences = split_sentences(text)
        terms = key_terms(text, limit=20)
        term_set = {t.lower() for t in terms}
        scored = []
        for i, sentence in enumerate(sentences):
            hits = sum(1 for t in tokenize(sentence) if t in term_set)
            position_bonus = 1.0 / (1 + i / 25)
            scored.append((hits + position_bonus, i, sentence))
        scored.sort(reverse=True)
        points = [s for _, _, s in sorted(scored[:max_points], key=lambda x: x[1])]
        translated = False
        if lang and lang != "original":
            points, translated = tr.translate_many(points, lang)
            terms, _ = tr.translate_many(terms[:12], lang)
        return {"points": points, "key_terms": terms[:12], "lang": lang,
                "translated": translated,
                "source": docs[0].name if source_id else None}

    def flashcards(self, count: int = 8) -> list[dict]:
        """Definition-style cards first ('X is ...'), then cloze cards."""
        from study import card_id

        cards: list[dict] = []
        seen: set[str] = set()
        for sentence, source in self._sentences_with_source():
            match = re.match(r"^([A-Z][\w\- ]{2,40}?)\s+(?:is|are|refers to|means)\s+(.+)$", sentence)
            if match:
                term = re.sub(r"^(?:An|A|The)\s+", "", match.group(1).strip())
                bad_start = term.split()[0].lower() in {
                    "those", "these", "this", "that", "it", "they", "there"}
                if not bad_start and term.lower() not in seen and len(term.split()) <= 5:
                    seen.add(term.lower())
                    front = f"What is {term}?"
                    cards.append({"id": card_id(front), "front": front,
                                  "back": sentence, "topic": term.lower(),
                                  "source": source})
            if len(cards) >= count:
                return cards
        terms = [t for t in key_terms(self._all_text(), limit=40) if " " in t or len(t) > 5]
        for sentence, source in self._sentences_with_source():
            for term in terms:
                if term.lower() in sentence.lower() and term.lower() not in seen:
                    seen.add(term.lower())
                    blanked = re.sub(re.escape(term), "_____", sentence, flags=re.IGNORECASE)
                    front = f"Fill in the blank: {blanked}"
                    cards.append({"id": card_id(front), "front": front,
                                  "back": term, "topic": term.lower(),
                                  "source": source})
                    break
            if len(cards) >= count:
                break
        return cards

    def quiz(self, count: int = 5, seed: int = 42) -> list[dict]:
        rng = random.Random(seed)
        terms = [t for t in key_terms(self._all_text(), limit=60) if len(t) > 3]
        questions: list[dict] = []
        used: set[str] = set()
        for sentence, source in self._sentences_with_source():
            for term in terms:
                if term.lower() in used:
                    continue
                if re.search(rf"\b{re.escape(term)}\b", sentence, flags=re.IGNORECASE):
                    distractors = [t for t in terms
                                   if t.lower() != term.lower() and t.lower() not in sentence.lower()]
                    if len(distractors) < 3:
                        continue
                    options = rng.sample(distractors, 3) + [term]
                    rng.shuffle(options)
                    used.add(term.lower())
                    questions.append({
                        "question": "Fill in the blank: " + re.sub(
                            rf"\b{re.escape(term)}\b", "_____", sentence, flags=re.IGNORECASE),
                        "options": options,
                        "answer": term,
                        "topic": term.lower(),
                        "source": source,
                    })
                    break
            if len(questions) >= count:
                break
        return questions
