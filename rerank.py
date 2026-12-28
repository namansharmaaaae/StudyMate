"""Cross-encoder re-ranking of the hybrid retrieval candidate pool.

Provider via STUDY_MATE_RERANKER: auto (sentence-transformers, else
fastembed, else the lexical scorer), lexical, or off. The lexical
scorer is not a neural cross-encoder; it scores term coverage, phrase
match and proximity jointly over (question, chunk).
"""
from __future__ import annotations

import math
import os
import re

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-']*")
STOP = set("a an the and or of to in is are was were be been what which who "
           "how why when where does do did can could should would".split())


def _tokens(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOP and len(t) > 1]


class LexicalCrossScorer:
    name = "lexical cross-feature scorer (not neural)"
    neural = False

    def score(self, query: str, texts: list[str]) -> list[float]:
        q_tokens = _tokens(query)
        q_set = set(q_tokens)
        if not q_set:
            return [0.0] * len(texts)
        scores = []
        for text in texts:
            tokens = _tokens(text)
            token_set = set(tokens)
            coverage = len(q_set & token_set) / len(q_set)
            lower = text.lower()
            phrase = 1.0 if query.lower().strip("?") in lower else 0.0
            bigrams = [" ".join(q_tokens[i:i + 2]) for i in range(len(q_tokens) - 1)]
            bigram_hits = (sum(1 for b in bigrams if b in lower) / len(bigrams)
                           if bigrams else 0.0)
            positions = [i for i, t in enumerate(tokens) if t in q_set]
            if len(positions) >= 2:
                span = positions[-1] - positions[0] + 1
                proximity = len(positions) / span
            else:
                proximity = 0.0
            scores.append(0.55 * coverage + 0.20 * bigram_hits
                          + 0.15 * proximity + 0.10 * phrase)
        return scores


class SentenceTransformerReranker:
    neural = True

    def __init__(self, model_name: str | None = None):
        from sentence_transformers import CrossEncoder

        self.model_name = model_name or os.environ.get(
            "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
        self.name = f"cross-encoder:{self.model_name}"
        self._model = CrossEncoder(self.model_name)

    def score(self, query: str, texts: list[str]) -> list[float]:
        raw = self._model.predict([(query, t) for t in texts])
        # Squash logits to 0..1 so scores are comparable across providers.
        return [1.0 / (1.0 + math.exp(-float(s))) for s in raw]


class FastEmbedReranker:
    neural = True

    def __init__(self, model_name: str | None = None):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model_name = model_name or os.environ.get(
            "RERANKER_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
        self.name = f"fastembed-cross-encoder:{self.model_name}"
        self._model = TextCrossEncoder(model_name=self.model_name)

    def score(self, query: str, texts: list[str]) -> list[float]:
        raw = list(self._model.rerank(query, texts))
        return [1.0 / (1.0 + math.exp(-float(s))) for s in raw]


def get_reranker(preference: str | None = None):
    preference = (preference or os.environ.get("STUDY_MATE_RERANKER", "auto")).lower()
    if preference in ("off", "none"):
        return None
    if preference == "lexical":
        return LexicalCrossScorer()
    if preference in ("cross-encoder", "sentence-transformers", "st"):
        return SentenceTransformerReranker()
    if preference == "fastembed":
        return FastEmbedReranker()
    for cls in (SentenceTransformerReranker, FastEmbedReranker):
        try:
            return cls()
        except Exception:
            continue
    return LexicalCrossScorer()
