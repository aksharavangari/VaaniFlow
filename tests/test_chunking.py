import unittest

from app.chunking import chunk_text, split_sentences


class ChunkingTests(unittest.TestCase):
    def test_split_sentences_english(self):
        text = "Hello world. This is fine! Yes?"
        self.assertEqual(["Hello world.", "This is fine!", "Yes?"], split_sentences(text))

    def test_split_sentences_hindi_danda(self):
        text = "नमस्ते। यह जाँच है। धन्यवाद।"
        self.assertEqual(["नमस्ते।", "यह जाँच है।", "धन्यवाद।"], split_sentences(text))

    def test_split_sentences_telugu(self):
        text = "నమస్కారం. ఇది పరీక్ష. ధన్యవాదాలు."
        self.assertEqual(["నమస్కారం.", "ఇది పరీక్ష.", "ధన్యవాదాలు."], split_sentences(text))

    def test_chunk_text_preserves_content(self):
        text = "Hello world. This is a test. Another sentence here."
        chunks = chunk_text(text, max_chars=25)
        self.assertGreater(len(chunks), 1)
        joined = " ".join(chunks)
        for word in ["Hello", "world.", "test.", "Another", "here."]:
            self.assertIn(word, joined)

    def test_long_sentence_splits_on_words(self):
        text = "one two three four five six seven eight nine ten"
        chunks = chunk_text(text, max_chars=15)
        self.assertTrue(all(len(c) <= 15 for c in chunks))
        self.assertEqual(text.split(), " ".join(chunks).split())

    def test_empty(self):
        self.assertEqual([], chunk_text("   "))

    def test_exact_500_chars_input_can_be_chunked(self):
        text = ("Hello world. " * 50).strip()[:500]
        self.assertEqual(500, len(text))
        chunks = chunk_text(text, max_chars=180)
        self.assertGreater(len(chunks), 1)
        # No content loss: all words present
        self.assertEqual(text.split(), " ".join(chunks).split())


if __name__ == "__main__":
    unittest.main()
