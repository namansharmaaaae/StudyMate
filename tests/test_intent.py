import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from rag import StudyAssistant  # noqa: E402

NOTES = ("The minor project builds an audio transcription system. "
         "It converts lecture recordings into searchable text. "
         "Whisper models transcribe speech with high accuracy. "
         "The system indexes transcripts for question answering.")


class TestIntentAnswers(unittest.TestCase):
    def setUp(self):
        self.assistant = StudyAssistant()
        self.doc = self.assistant.add_document("project.txt", [NOTES])

    def test_summary_request_returns_summary_not_no_match(self):
        for q in ("Can you give me a summary of the transcript?",
                  "What you find in my notes.",
                  "What is this document about?"):
            result = self.assistant.ask(q, source_id=self.doc.doc_id)
            self.assertEqual(result["mode"], "summary-intent", q)
            self.assertIn("transcription", result["answer"].lower())

    def test_whats_inside_it(self):
        result = self.assistant.ask("Can you tell me what's inside it?")
        self.assertIn(result["mode"], ("summary-intent", "summary-fallback"))
        self.assertIn("transcription", result["answer"].lower())

    def test_greeting_confirms_reading(self):
        result = self.assistant.ask("Hi, so can you read? Can you?")
        self.assertEqual(result["mode"], "greeting")
        self.assertIn("project.txt", result["answer"])

    def test_many_phrasings_route_to_summary(self):
        for q in ("give me the crux", "what all is covered here",
                  "brief me on this", "describe the contents",
                  "explain this document", "topics covered?"):
            result = self.assistant.ask(q)
            self.assertIn(result["mode"],
                          ("summary-intent", "summary-fallback"), q)

    def test_off_topic_still_admits_no_match(self):
        result = self.assistant.ask("What is the capital of France?")
        self.assertEqual(result["mode"], "no-match")

    def test_normal_question_still_retrieves(self):
        result = self.assistant.ask("What does Whisper do?")
        self.assertNotEqual(result["mode"], "no-match")
        self.assertTrue(result["citations"])


if __name__ == "__main__":
    unittest.main()
