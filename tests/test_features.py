import io
import sys
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import ingest  # noqa: E402
import study  # noqa: E402
from rag import StudyAssistant  # noqa: E402
from rerank import LexicalCrossScorer  # noqa: E402
from store import Store  # noqa: E402

SAMPLE = (Path(__file__).parent.parent / "data" / "sample_notes.md").read_text()


def loaded_assistant() -> StudyAssistant:
    assistant = StudyAssistant()
    pages = [p.strip() for p in SAMPLE.split("<!-- page -->") if p.strip()]
    assistant.add_document("sample_notes.md", pages)
    return assistant


class TestConversation(unittest.TestCase):
    def setUp(self):
        self.assistant = loaded_assistant()

    def test_follow_up_is_rewritten_with_context(self):
        history = [{"role": "user",
                    "content": "Why does RAG reduce hallucinations?"}]
        rewritten = self.assistant.rewrite_query("explain that simpler", history)
        self.assertIn("hallucination", rewritten.lower())

    def test_standalone_question_is_not_rewritten(self):
        history = [{"role": "user", "content": "What is FAISS used for exactly?"}]
        question = "How does reciprocal rank fusion combine two rankings?"
        self.assertEqual(self.assistant.rewrite_query(question, history), question)

    def test_answer_modes_and_confidence(self):
        result = self.assistant.ask("Why does RAG reduce hallucinations?",
                                    mode="exam")
        self.assertEqual(result["answer_mode"], "exam")
        self.assertIn(result["confidence"]["level"], ("high", "medium", "low"))
        self.assertTrue(result["citations"])
        self.assertIn("rerank_score", result["citations"][0])
        one = self.assistant.ask("Why does RAG reduce hallucinations?",
                                 mode="oneliner")
        self.assertLessEqual(len(one["answer"].split(". ")), 3)

    def test_no_match_has_zero_confidence(self):
        result = self.assistant.ask("What is the capital of France?")
        self.assertEqual(result["confidence"]["level"], "none")


class TestReranker(unittest.TestCase):
    def test_lexical_cross_scorer_prefers_joint_match(self):
        scorer = LexicalCrossScorer()
        scores = scorer.score("vector database indexing", [
            "A vector database stores embeddings. Indexing makes search fast.",
            "The database of recipes contains vector illustrations.",
        ])
        self.assertGreater(scores[0], scores[1])


class TestStudyTools(unittest.TestCase):
    def test_sm2_intervals_grow_and_reset(self):
        srs = study.SpacedRepetition()
        now = 1_000_000.0
        first = srs.review("c1", 5, now=now)
        self.assertEqual(first["interval_days"], 1)
        second = srs.review("c1", 5, now=now)
        self.assertEqual(second["interval_days"], 6)
        third = srs.review("c1", 4, now=now)
        self.assertGreater(third["interval_days"], 6)
        lapsed = srs.review("c1", 1, now=now)
        self.assertEqual(lapsed["interval_days"], 1)
        self.assertEqual(lapsed["repetitions"], 0)

    def test_weak_topics_surface(self):
        tracker = study.ProgressTracker()
        for _ in range(3):
            tracker.record("normalisation", False)
        tracker.record("indexing", True)
        tracker.record("indexing", True)
        report = tracker.report()
        self.assertEqual(report["weak_topics"][0]["topic"], "normalisation")

    def test_mock_scoring_by_topic(self):
        questions = [
            {"question": "q1", "answer": "a", "topic": "rag"},
            {"question": "q2", "answer": "b", "topic": "faiss"},
        ]
        report = study.score_mock(questions, ["a", "x"])
        self.assertEqual(report["score"], 1)
        self.assertEqual(report["percentage"], 50.0)

    def test_exports(self):
        cards = [{"front": "What is RAG?", "back": "Retrieval augmented generation."}]
        self.assertIn("What is RAG?\tRetrieval", study.export_flashcards_anki(cards))
        self.assertIn("# StudyMate summary", study.export_summary_markdown(
            {"points": ["p"], "key_terms": ["rag"]}))
        self.assertIn("✓", study.export_quiz_markdown(
            [{"question": "q", "options": ["a", "b"], "answer": "a"}]))

    def test_flashcards_and_quiz_have_topics_and_sources(self):
        assistant = loaded_assistant()
        cards = assistant.flashcards()
        self.assertTrue(all(c["id"] and c["topic"] and c["source"] for c in cards))
        quiz = assistant.quiz()
        self.assertTrue(all(q["topic"] and q["source"] for q in quiz))


class TestIngestion(unittest.TestCase):
    def test_docx_extraction(self):
        xml = ('<?xml version="1.0"?><w:document '
               'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
               '<w:body><w:p><w:r><w:t>Normalisation reduces redundancy.</w:t>'
               '</w:r></w:p></w:body></w:document>')
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("word/document.xml", xml)
        pages = ingest.extract_docx_pages(buffer.getvalue())
        self.assertIn("Normalisation", pages[0])

    def test_pptx_extraction(self):
        xml = ('<?xml version="1.0"?><p:sld '
               'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
               'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
               '<p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r>'
               '<a:t>Indexing speeds up queries</a:t>'
               '</a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>')
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("ppt/slides/slide1.xml", xml)
        pages = ingest.extract_pptx_pages(buffer.getvalue())
        self.assertIn("Indexing", pages[0])

    def test_youtube_id_parsing(self):
        self.assertEqual(
            ingest.youtube_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ"),
            "dQw4w9WgXcQ")
        self.assertEqual(
            ingest.youtube_video_id("https://youtu.be/dQw4w9WgXcQ?t=3"),
            "dQw4w9WgXcQ")
        self.assertIsNone(ingest.youtube_video_id("https://example.com"))


class TestPersistence(unittest.TestCase):
    def test_store_round_trip(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(tmp)
            store.state["documents"] = [{"name": "a.md", "pages": ["hello"]}]
            store.state["history"] = [{"role": "user", "content": "hi"}]
            store.save()
            restored = Store(tmp)
            self.assertEqual(restored.state["documents"][0]["name"], "a.md")
            self.assertEqual(restored.state["history"][0]["content"], "hi")


if __name__ == "__main__":
    unittest.main()
