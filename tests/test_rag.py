import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from embeddings import HashingEmbedder, VectorIndex  # noqa: E402
from rag import StudyAssistant  # noqa: E402

SAMPLE = (Path(__file__).parent.parent / "data" / "sample_notes.md").read_text()


def loaded_assistant() -> StudyAssistant:
    assistant = StudyAssistant()
    pages = [p.strip() for p in SAMPLE.split("<!-- page -->") if p.strip()]
    assistant.add_document("sample_notes.md", pages)
    return assistant


class TestStudyAssistant(unittest.TestCase):
    def setUp(self):
        self.assistant = loaded_assistant()

    def test_documents_are_chunked_with_pages(self):
        stats = self.assistant.stats()
        self.assertEqual(stats["documents"][0]["pages"], 3)
        self.assertGreater(stats["total_chunks"], 3)

    def test_ask_returns_grounded_answer_with_citations(self):
        result = self.assistant.ask("Why does RAG reduce hallucinations?")
        self.assertIn("hallucination", result["answer"].lower())
        self.assertTrue(result["citations"])
        self.assertIn("p.", result["citations"][0]["source"])

    def test_ask_about_missing_topic_admits_it(self):
        result = self.assistant.ask("What is the capital of France?")
        self.assertEqual(result["mode"], "no-match")

    def test_summary_flashcards_and_quiz(self):
        self.assertTrue(self.assistant.summary()["points"])
        cards = self.assistant.flashcards()
        self.assertTrue(cards)
        self.assertTrue(all(c["front"] and c["back"] for c in cards))
        quiz = self.assistant.quiz()
        self.assertTrue(quiz)
        for question in quiz:
            self.assertIn(question["answer"], question["options"])
            self.assertEqual(len(question["options"]), 4)


class TestHybridRetrieval(unittest.TestCase):
    def test_stats_report_hybrid_retrieval(self):
        assistant = loaded_assistant()
        retrieval = assistant.stats()["retrieval"]
        self.assertIn("hybrid", retrieval["mode"])
        self.assertEqual(retrieval["embedding_dim"], 384)
        # Dense vectors build in the background after upload.
        self.assertIn(retrieval["vector_backend"],
                      ("faiss-IndexFlatIP", "exact-cosine", "tfidf-only"))

    def test_citations_carry_component_scores(self):
        assistant = loaded_assistant()
        citation = assistant.ask("Why does RAG reduce hallucinations?")["citations"][0]
        self.assertIn("tfidf_score", citation)
        self.assertIn("dense_score", citation)

    def test_vector_index_finds_matching_chunk(self):
        assistant = loaded_assistant()
        chunks = [c for d in assistant.documents.values() for c in d.chunks]
        index = VectorIndex(chunks, HashingEmbedder())
        hits = index.search("cosine similarity embeddings vector database", top_k=2)
        self.assertTrue(hits)
        self.assertEqual(hits[0][0].page, 2)


if __name__ == "__main__":
    unittest.main()
