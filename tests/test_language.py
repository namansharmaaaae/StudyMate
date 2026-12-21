import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent.parent))
import translate as tr  # noqa: E402
from rag import StudyAssistant, split_sentences  # noqa: E402

HINDI_LECTURE = (
    "मशीन लर्निंग कृत्रिम बुद्धिमत्ता की एक शाखा है। "
    "न्यूरल नेटवर्क मानव मस्तिष्क से प्रेरित होता है। "
    "प्रशिक्षण के दौरान मॉडल डेटा से पैटर्न सीखता है। "
    "ओवरफिटिंग तब होती है जब मॉडल प्रशिक्षण डेटा को रट लेता है।"
)
ENGLISH_NOTES = (
    "Photosynthesis is how plants convert sunlight into energy. "
    "Chlorophyll in leaves absorbs light for photosynthesis. "
    "The process releases oxygen as a by-product."
)


def fake_translate(text, target):
    return f"[{target}] {text}", True


class TestTranslateHelpers(unittest.TestCase):
    def test_detect_script(self):
        self.assertEqual(tr.detect_script(HINDI_LECTURE), "hi")
        self.assertEqual(tr.detect_script(ENGLISH_NOTES), "en")

    def test_hinglish_transliteration_is_roman(self):
        roman = tr.to_hinglish("पढ़ाई करना ज़रूरी है।")
        self.assertTrue(all(ord(c) < 128 for c in roman))
        self.assertIn("padha", roman)

    def test_already_in_target_language_is_unchanged(self):
        text, done = tr.translate(HINDI_LECTURE, "hi")
        self.assertEqual(text, HINDI_LECTURE)
        self.assertFalse(done)

    def test_offline_switch_returns_original(self):
        with patch.dict(os.environ, {"STUDY_MATE_TRANSLATE": "off"}):
            text, done = tr.translate(ENGLISH_NOTES, "hi")
        self.assertEqual(text, ENGLISH_NOTES)
        self.assertFalse(done)

    def test_hindi_sentences_split_on_danda(self):
        self.assertEqual(len(split_sentences(HINDI_LECTURE)), 4)


class TestScopedAndTranslated(unittest.TestCase):
    def setUp(self):
        self.assistant = StudyAssistant()
        self.lecture = self.assistant.add_document(
            "YouTube lecture (abc123)", [HINDI_LECTURE])
        self.notes = self.assistant.add_document(
            "biology.txt", [ENGLISH_NOTES])

    def test_summary_scoped_to_one_source(self):
        summary = self.assistant.summary(source_id=self.notes.doc_id)
        joined = " ".join(summary["points"])
        self.assertIn("Photosynthesis", joined)
        self.assertNotIn("मशीन", joined)
        self.assertEqual(summary["source"], "biology.txt")

    def test_summary_translated(self):
        with patch.object(tr, "_google_translate",
                          side_effect=lambda text, target: f"[{target}] {text}"):
            summary = self.assistant.summary(
                lang="en", source_id=self.lecture.doc_id)
        self.assertTrue(summary["translated"])
        self.assertTrue(summary["points"][0].startswith("[en]"))

    def test_ask_scoped_to_youtube_lecture(self):
        result = self.assistant.ask(
            "न्यूरल नेटवर्क क्या है?", source_id=self.lecture.doc_id)
        self.assertTrue(result["citations"])
        for citation in result["citations"]:
            self.assertIn("YouTube lecture", citation["source"])

    def test_ask_answer_translated(self):
        with patch.object(tr, "translate", side_effect=fake_translate):
            result = self.assistant.ask(
                "What is photosynthesis?", lang="hi",
                source_id=self.notes.doc_id)
        self.assertTrue(result["translated"])
        self.assertTrue(result["answer"].startswith("[hi]"))


if __name__ == "__main__":
    unittest.main()
