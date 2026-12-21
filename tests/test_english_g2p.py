"""Tests for the English text-to-phone front end for the Vachik Spanda English model."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from app.english_g2p import (
    ENGLISH_PHONES,
    EN_PHONE2ID,
    _espeak_ipa,
    _map_ipa_to_phones,
    english_text_to_ids,
    normalize_english_text,
    text_to_phones_english,
    validate_english_text,
)


class TestEnglishPhoneInventory(unittest.TestCase):
    def test_english_inventory_has_90_phones(self) -> None:
        self.assertEqual(90, len(ENGLISH_PHONES))

    def test_english_special_tokens(self) -> None:
        self.assertEqual("<pad>", ENGLISH_PHONES[0])
        self.assertEqual("<bos>", ENGLISH_PHONES[1])
        self.assertEqual("<eos>", ENGLISH_PHONES[2])
        self.assertEqual("_", ENGLISH_PHONES[3])
        self.assertEqual(",", ENGLISH_PHONES[4])
        self.assertEqual(".", ENGLISH_PHONES[5])
        self.assertEqual("?", ENGLISH_PHONES[6])
        self.assertEqual("!", ENGLISH_PHONES[7])

    def test_english_shared_prefix_phones(self) -> None:
        self.assertEqual(["a", "aa", "i"], ENGLISH_PHONES[8:11])

    def test_english_stress_tokens(self) -> None:
        self.assertEqual("en_ˈ", ENGLISH_PHONES[88])
        self.assertEqual("en_ˌ", ENGLISH_PHONES[89])
        self.assertEqual(88, EN_PHONE2ID["en_ˈ"])
        self.assertEqual(89, EN_PHONE2ID["en_ˌ"])

    def test_english_phone_ids_are_sequential(self) -> None:
        self.assertEqual(list(range(len(ENGLISH_PHONES))), list(EN_PHONE2ID.values()))


class TestEnglishNormalization(unittest.TestCase):
    def test_normalizes_whitespace(self) -> None:
        self.assertEqual("Hello World", normalize_english_text("  Hello   World  "))

    def test_normalizes_dash(self) -> None:
        self.assertEqual("Hello-World", normalize_english_text("Hello\u2013World"))


class TestEnglishValidation(unittest.TestCase):
    def test_empty_text_rejected(self) -> None:
        for text in ("", "   ", "\u200c", "\u200d"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    validate_english_text(text)

    def test_digits_accepted_and_spoken(self) -> None:
        validate_english_text("Hello 123")
        self.assertEqual(
            "Hello one hundred twenty three",
            normalize_english_text("Hello 123"),
        )
        ids, phones = english_text_to_ids("Hello 123")
        self.assertTrue(all(0 <= int(i) < 90 for i in ids))
        self.assertIn("en_ə", phones)

    def test_abbreviations_and_symbols_expanded(self) -> None:
        normalized = normalize_english_text("e.g. 3 & 2 = 5, i.e. five")
        self.assertIn("for example", normalized)
        self.assertIn("that is", normalized)
        self.assertIn(" and ", normalized)
        self.assertIn(" equals ", normalized)

    def test_ordinals_and_times_expanded(self) -> None:
        self.assertEqual("the first item", normalize_english_text("the 1st item"))
        self.assertEqual("at three thirty", normalize_english_text("at 3:30"))

    def test_latin_text_accepted(self) -> None:
        validate_english_text("Hello world.")

    def test_unsupported_character_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported character"):
            validate_english_text("नमस्ते")

    def test_too_long_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Text is too long"):
            validate_english_text("a" * 501)


class TestEnglishG2P(unittest.TestCase):
    def test_text_to_phones_english_bos_eos(self) -> None:
        with patch("app.english_g2p._espeak_ipa", return_value="həllo"):
            phones = text_to_phones_english("Hello")
        self.assertEqual(["<bos>", "h", "en_ə", "l", "l", "oo", "<eos>"], phones)

    def test_text_to_phones_english_punctuation(self) -> None:
        with patch("app.english_g2p._espeak_ipa", return_value="həllo"):
            phones = text_to_phones_english("Hello.")
        self.assertEqual(["<bos>", "h", "en_ə", "l", "l", "oo", ".", "<eos>"], phones)

    def test_map_ipa_to_phones_removes_length_marks(self) -> None:
        self.assertEqual(["h", "en_ə", "l", "l", "oo"], _map_ipa_to_phones("həːllo"))

    def test_english_text_to_ids_returns_tokens_and_phones(self) -> None:
        with patch("app.english_g2p._espeak_ipa", return_value="həllo"):
            ids, phones = english_text_to_ids("Hello")
        self.assertIsInstance(ids, np.ndarray)
        self.assertEqual([1, 55, 65, 50, 50, 17, 2], [int(i) for i in ids])
        self.assertEqual(["<bos>", "h", "en_ə", "l", "l", "oo", "<eos>"], phones)

    def test_english_text_to_ids_rejects_empty(self) -> None:
        with self.assertRaises(ValueError):
            english_text_to_ids("")

    def test_espeak_ipa_missing_binary_raises(self) -> None:
        with patch("app.english_g2p.shutil.which", return_value=None):
            with self.assertRaises(RuntimeError):
                _espeak_ipa("Hello")


if __name__ == "__main__":
    unittest.main()
