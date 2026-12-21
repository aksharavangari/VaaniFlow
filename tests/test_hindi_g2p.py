"""Tests for the Devanagari text-to-phone front end for the Vachik Spanda Hindi model."""

from __future__ import annotations

import unittest

from app.hindi_g2p import (
    HINDI_MODEL_ID,
    PhoneTable,
    load_hindi_phone_table,
    normalize_hindi_text,
    text_to_hindi_phones,
    text_to_hindi_token_ids,
    validate_hindi_text,
)
from app.hindi_g2p import HindiG2PError


class TestHindiPhoneTable(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.table = load_hindi_phone_table()

    def test_hindi_phone_inventory_is_official(self) -> None:
        self.assertEqual(65, len(self.table.phones))
        self.assertEqual(("a", "aa", "i"), self.table.phones[8:11])
        self.assertEqual(tuple(range(8, 65)), self.table.spoken_ids)
        self.assertEqual(tuple(range(1, 8)), self.table.skip_ids)
        self.assertEqual(1, self.table.phone_to_id["<bos>"])
        self.assertEqual(2, self.table.phone_to_id["<eos>"])
        self.assertEqual(3, self.table.phone_to_id["_"])

    def test_hindi_tokenizer_rejects_wrong_inventory(self) -> None:
        with self.assertRaises(HindiG2PError):
            PhoneTable.from_dict({"type": "not-vachik-phones", "phones": []})


class TestHindiNormalizationAndValidation(unittest.TestCase):
    def test_empty_text_rejected(self) -> None:
        for text in ("", "   ", "\u200c", "\u200d"):
            with self.subTest(text=text):
                with self.assertRaises(HindiG2PError):
                    validate_hindi_text(text)

    def test_normalizes_whitespace(self) -> None:
        self.assertEqual("नमस्ते", normalize_hindi_text("  नमस्ते  "))
        self.assertEqual("अ , आ.", normalize_hindi_text("अ  ,   आ."))

    def test_digits_rejected(self) -> None:
        with self.assertRaisesRegex(HindiG2PError, "Numbers are not supported"):
            validate_hindi_text("नमस्ते 123")
        with self.assertRaisesRegex(HindiG2PError, "Numbers are not supported"):
            validate_hindi_text("नमस्ते १")

    def test_latin_letters_rejected(self) -> None:
        with self.assertRaisesRegex(HindiG2PError, "English/Latin"):
            validate_hindi_text("hello")
        with self.assertRaisesRegex(HindiG2PError, "English/Latin"):
            validate_hindi_text("नमस्ते hello")

    def test_other_scripts_rejected(self) -> None:
        with self.assertRaisesRegex(HindiG2PError, "Devanagari"):
            validate_hindi_text("నమస్కారం")

    def test_unsupported_punctuation_rejected(self) -> None:
        for text in ("नमस्ते;", "नमस्ते:", "नमस्ते-"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(HindiG2PError, "Unsupported punctuation"):
                    validate_hindi_text(text)

    def test_unsupported_symbols_rejected(self) -> None:
        with self.assertRaisesRegex(HindiG2PError, "Unsupported character"):
            validate_hindi_text("नमस्ते😀")
        with self.assertRaisesRegex(HindiG2PError, "Unsupported character"):
            validate_hindi_text("नमस्ते$")

    def test_requires_at_least_one_hindi_character(self) -> None:
        with self.assertRaisesRegex(HindiG2PError, "at least one Hindi"):
            validate_hindi_text("?????")


class TestHindiG2P(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.table = load_hindi_phone_table()

    def test_simple_sentence_phones_and_ids(self) -> None:
        # Official Vachik adds a default sentence-final '.' when punctuation is absent.
        self.assertEqual(
            ["<bos>", "n", "a", "m", "a", "s", "t", "ee", ".", "<eos>"],
            text_to_hindi_phones("नमस्ते"),
        )
        self.assertEqual(
            [1, 42, 8, 47, 8, 54, 38, 15, 5, 2],
            text_to_hindi_token_ids("नमस्ते", self.table),
        )

    def test_official_sample_sentence_phones(self) -> None:
        text = "नमस्ते, कस्टमर केयर में आपका स्वागत है."
        phones = text_to_hindi_phones(text)
        self.assertEqual("<bos>", phones[0])
        self.assertEqual("<eos>", phones[-1])
        self.assertIn("_", phones)
        self.assertIn(",", phones)
        self.assertIn(".", phones)
        self.assertEqual(len(phones), len(text_to_hindi_token_ids(text, self.table)))
        for phone, token_id in zip(phones, text_to_hindi_token_ids(text, self.table)):
            self.assertGreaterEqual(token_id, 0)
            self.assertLess(token_id, len(self.table.phones))
            self.assertEqual(phone, self.table.phones[token_id])

    def test_punctuation_is_preserved_once(self) -> None:
        self.assertEqual(
            ["<bos>", "n", "a", "m", "a", "s", "t", "ee", ".", "<eos>"],
            text_to_hindi_phones("नमस्ते."),
        )

    def test_danda_and_double_danda_normalized_to_period(self) -> None:
        expected = text_to_hindi_phones("नमस्ते.")
        for text in ("नमस्ते।", "नमस्ते॥", "नमस्ते ।", "नमस्ते ॥"):
            with self.subTest(text=text):
                self.assertEqual(expected, text_to_hindi_phones(text))
                self.assertEqual(
                    text_to_hindi_token_ids("नमस्ते.", self.table),
                    text_to_hindi_token_ids(text, self.table),
                )

    def test_native_punctuation_hindi_sentences(self) -> None:
        samples = [
            "नमस्ते, कस्टमर केयर में आपका स्वागत है।",
            "आपका रीफंड पाँच कार्य दिनों में खाते में जमा होगा॥",
            "क्या आप मेरी बात सुन रहे हैं?",
        ]
        for text in samples:
            with self.subTest(text=text):
                normalized = validate_hindi_text(text)
                self.assertNotIn("।", normalized)
                self.assertNotIn("॥", normalized)
                phones = text_to_hindi_phones(text)
                self.assertEqual("<bos>", phones[0])
                self.assertEqual("<eos>", phones[-1])
                self.assertTrue(all(phone in self.table.phone_to_id for phone in phones))

    def test_consonant_cluster_with_matra(self) -> None:
        phones = text_to_hindi_phones("कस्टमर")
        self.assertEqual(
            ["<bos>", "k", "a", "s", "tx", "a", "m", "a", "r", ".", "<eos>"],
            phones,
        )


if __name__ == "__main__":
    unittest.main()
