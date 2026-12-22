"""Dense embeddings + FAISS vector search for StudyMate.

Three embedding providers, chosen by the STUDY_MATE_EMBEDDER env var:

  auto (default)        sentence-transformers if installed, else fastembed,
                        else the built-in hashing fallback
  sentence-transformers semantic embeddings via all-MiniLM-L6-v2 (384 dims)
  fastembed             semantic embeddings via ONNX (no PyTorch needed)
  hashing               zero-dependency fallback so the app and tests always
                        run; lexical, NOT semantic — for plumbing/demo only
  off                   disable dense retrieval (TF-IDF only)

Vectors are L2-normalised, so inner product == cosine similarity, which is
what FAISS IndexFlatIP computes. If faiss-cpu is not installed, an exact
NumPy/Python cosine search is used instead and reported honestly in stats.
"""
from __future__ import annotations

import hashlib
import math
import os
import re

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-']*")


def _normalise(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class HashingEmbedder:
    """Deterministic bag-of-words + character n-gram hashing vectors.

    This keeps the FAISS pipeline testable with no downloads, but it does
    not understand paraphrases the way a real embedding model does.
    """

    name = "hashing-fallback (not semantic)"
    semantic = False
    dense_threshold = 0.32

    def __init__(self, dim: int = 384):
        self.dim = dim

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vec = [0.0] * self.dim
            tokens = TOKEN_RE.findall(text.lower())
            features = list(tokens)
            for token in tokens:
                padded = f"#{token}#"
                features += [padded[i : i + 3] for i in range(len(padded) - 2)]
            for feature in features:
                digest = hashlib.md5(feature.encode()).digest()
                idx = int.from_bytes(digest[:4], "little") % self.dim
                vec[idx] += 1.0 if digest[4] % 2 == 0 else -1.0
            vectors.append(_normalise(vec))
        return vectors


class SentenceTransformerEmbedder:
    semantic = True
    dense_threshold = 0.30  # MiniLM cosines run lower than bge cosines

    def __init__(self, model_name: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name or os.environ.get(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        self.name = self.model_name
        self._model = SentenceTransformer(self.model_name)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return [[float(v) for v in row] for row in vectors]


class FastEmbedEmbedder:
    semantic = True
    dense_threshold = 0.45  # bge models give unrelated text ~0.35

    def __init__(self, model_name: str | None = None):
        from fastembed import TextEmbedding

        self.model_name = model_name or os.environ.get(
            "EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
        self.name = f"fastembed:{self.model_name}"
        self._model = TextEmbedding(model_name=self.model_name)
        self.dim = len(next(iter(self._model.embed(["dimension probe"]))))

    def encode(self, texts: list[str]) -> list[list[float]]:
        return [_normalise([float(v) for v in vec])
                for vec in self._model.embed(texts)]

    def encode_query(self, text: str) -> list[float]:
        # bge models expect an instruction prefix on the query side only.
        if "bge" in self.model_name.lower():
            text = ("Represent this sentence for searching relevant passages: "
                    + text)
        return self.encode([text])[0]


def get_embedder(preference: str | None = None):
    """Return an embedder, or None when dense retrieval is switched off."""
    preference = (preference or os.environ.get("STUDY_MATE_EMBEDDER", "auto")).lower()
    if preference in ("off", "none", "tfidf"):
        return None
    if preference == "hashing":
        return HashingEmbedder()
    if preference in ("sentence-transformers", "sentence_transformers", "st"):
        return SentenceTransformerEmbedder()
    if preference == "fastembed":
        return FastEmbedEmbedder()
    # auto: best available semantic provider, else the fallback
    for cls in (SentenceTransformerEmbedder, FastEmbedEmbedder):
        try:
            return cls()
        except Exception:
            continue
    return HashingEmbedder()


class VectorIndex:
    """FAISS IndexFlatIP when faiss-cpu is installed; exact cosine otherwise."""

    def __init__(self, chunks, embedder):
        self.chunks = list(chunks)
        self.embedder = embedder
        self.backend = "exact-cosine"
        self._faiss_index = None
        self._vectors: list[list[float]] = []
        if not self.chunks:
            return
        # Embedding cache on the embedder: re-uploading must not
        # re-embed every old document. Only new chunk text is encoded.
        cache = getattr(embedder, "_vector_cache", None)
        if cache is None:
            cache = embedder._vector_cache = {}
            # Warm the cache from Postgres so restarts stay fast.
            try:
                import db as dbmod, json as _json
                if dbmod.database_url():
                    _db = dbmod.DB("unused.db")
                    _db.execute("CREATE TABLE IF NOT EXISTS chunk_vectors"
                                " (hash TEXT PRIMARY KEY, vector JSONB)")
                    for row in _db.execute(
                            "SELECT hash, vector FROM chunk_vectors"):
                        vec = row["vector"]
                        cache[row["hash"]] = (_json.loads(vec)
                                              if isinstance(vec, str) else vec)
                    embedder._vector_db = _db
            except Exception:
                pass
        keys = [hashlib.md5(c.text.encode()).hexdigest()
                for c in self.chunks]
        missing = [c.text for c, k in zip(self.chunks, keys)
                   if k not in cache]
        if missing:
            fresh = embedder.encode(missing)
            for text, vec in zip(missing, fresh):
                cache[hashlib.md5(text.encode()).hexdigest()] = vec
            _db = getattr(embedder, "_vector_db", None)
            if _db is not None:
                try:
                    import json as _json
                    for text, vec in zip(missing, fresh):
                        _db.execute(
                            "INSERT INTO chunk_vectors (hash, vector)"
                            " VALUES (?, ?::jsonb) ON CONFLICT (hash)"
                            " DO NOTHING",
                            (hashlib.md5(text.encode()).hexdigest(),
                             _json.dumps(vec)))
                except Exception:
                    pass
        self._vectors = [cache[k] for k in keys]
        try:
            import faiss
            import numpy as np

            matrix = np.asarray(self._vectors, dtype="float32")
            faiss.normalize_L2(matrix)
            self._faiss_index = faiss.IndexFlatIP(matrix.shape[1])
            self._faiss_index.add(matrix)
            self.backend = "faiss-IndexFlatIP"
        except Exception:
            self._faiss_index = None

    def search(self, query: str, top_k: int = 8) -> list[tuple[object, float]]:
        if not self.chunks:
            return []
        top_k = min(top_k, len(self.chunks))
        encode_query = getattr(self.embedder, "encode_query", None)
        query_vec = _normalise(encode_query(query) if encode_query
                               else self.embedder.encode([query])[0])
        if self._faiss_index is not None:
            import numpy as np

            scores, indices = self._faiss_index.search(
                np.asarray([query_vec], dtype="float32"), top_k)
            return [(self.chunks[int(i)], float(s))
                    for s, i in zip(scores[0], indices[0]) if i >= 0]
        scored = [
            (chunk, sum(q * v for q, v in zip(query_vec, vec)))
            for chunk, vec in zip(self.chunks, self._vectors)
        ]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]

    # -- persistence -------------------------------------------------------
    def save(self, directory: str) -> dict:
        """Persist the FAISS index (or raw vectors) plus chunk metadata."""
        import json
        from pathlib import Path

        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        meta = {
            "backend": self.backend,
            "embedder": self.embedder.name,
            "dim": self.embedder.dim,
            "chunks": [
                {"doc_id": c.doc_id, "doc_name": c.doc_name, "page": c.page,
                 "index": c.index, "text": c.text}
                for c in self.chunks
            ],
        }
        if self._faiss_index is not None:
            import faiss

            faiss.write_index(self._faiss_index, str(path / "index.faiss"))
        else:
            meta["vectors"] = self._vectors
        (path / "index_meta.json").write_text(json.dumps(meta), encoding="utf-8")
        return {"saved_to": str(path), "backend": self.backend,
                "chunks": len(self.chunks)}
