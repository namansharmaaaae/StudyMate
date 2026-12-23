"""Compare TF-IDF, embeddings, hybrid, hybrid + re-ranking.

Metrics: hit@1, hit@4, MRR over eval/questions.json.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from rag import StudyAssistant, HybridIndex

def rank_of(hits, expected):
    for i, hit in enumerate(hits, 1):
        if expected.lower() in hit[0].text.lower():
            return i
    return None

def main():
    root = Path(__file__).parent.parent
    text = (root / "data/sample_notes.md").read_text(encoding="utf-8")
    pages = [p.strip() for p in text.split("<!-- page -->") if p.strip()]
    questions = json.loads((Path(__file__).parent / "questions.json").read_text())
    assistant = StudyAssistant()
    assistant.add_document("sample_notes.md", pages)
    chunks = assistant.index.chunks
    hybrid = HybridIndex(chunks, reranker=None)
    reranked = HybridIndex(chunks)
    methods = {"tfidf": [], "embeddings": [], "hybrid": [], "hybrid+rerank": []}
    for q in questions:
        exp = q["expected"]
        methods["tfidf"].append(rank_of(hybrid.tfidf.search(q["question"], top_k=8), exp))
        if hybrid.dense:
            methods["embeddings"].append(rank_of(hybrid.dense.search(q["question"], top_k=8), exp))
        methods["hybrid"].append(rank_of(hybrid.search(q["question"], top_k=8), exp))
        methods["hybrid+rerank"].append(rank_of(reranked.search(q["question"], top_k=8), exp))
    for name, ranks in methods.items():
        if not ranks:
            print(f"{name:16s} (unavailable)")
            continue
        n = len(ranks)
        hit1 = sum(1 for r in ranks if r == 1) / n
        hit4 = sum(1 for r in ranks if r and r <= 4) / n
        mrr = sum(1 / r for r in ranks if r) / n
        print(f"{name:16s} hit@1={hit1:.2f} hit@4={hit4:.2f} MRR={mrr:.2f}")

if __name__ == "__main__":
    main()
