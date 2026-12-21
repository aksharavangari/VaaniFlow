"""Tests for the independent Telugu grapheme-to-phone front end."""

from __future__ import annotations

import unittest

from app.telugu_g2p import (
    ALLOWED_PUNCTUATION,
    PhoneTable,
    TeluguG2PError,
    load_phone_table,
    normalize_telugu_text,
    text_to_phones,
    text_to_token_ids,
    validate_telugu_text,
)


def _official_tokenizer_path() -> str:
    from huggingface_hub import hf_hub_download

    from app.telugu_g2p import TELUGU_MODEL_ID

    try:
        return hf_hub_download(
            repo_id=TELUGU_MODEL_ID,
            filename="tokenizer.json",
            local_files_only=True,
        )
    except Exception as exc:  # pragma: no cover - depends on Phase 1 cache
        raise unittest.SkipTest(
            "Official tokenizer.json is not cached; run Phase 1 first."
        ) from exc


class TestPhoneTable(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.table = load_phone_table(_official_tokenizer_path())

    def test_phone_inventory_is_official(self) -> None:
        self.assertEqual(65, len(self.table.phones))
        self.assertEqual(tuple(range(8, 65)), self.table.spoken_ids)
        self.assertEqual(tuple(range(1, 8)), self.table.skip_ids)

    def test_documented_special_phone_ids(self) -> None:
        expected = {
            "<pad>": 0,
            "<bos>": 1,
            "<eos>": 2,
            "_": 3,
            ",": 4,
            ".": 5,
            "?": 6,
            "!": 7,
            "a": 8,
            "w": 51,
            "u": 12,
            "n": 42,
        }
        for phone, phone_id in expected.items():
            self.assertEqual(phone_id, self.table.phone_to_id[phone])

    def test_allowed_punctuation_matches_tokenizer(self) -> None:
        self.assertEqual(frozenset(".,?!"), ALLOWED_PUNCTUATION)
        for phone in ALLOWED_PUNCTUATION:
            self.assertIn(phone, self.table.phone_to_id)


class TestNormalizationAndValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.table = load_phone_table(_official_tokenizer_path())

    def test_normalizes_whitespace(self) -> None:
        self.assertEqual("నమస్కారం.", normalize_telugu_text("  నమస్కారం.  "))
        self.assertEqual("అ , ఆ.", normalize_telugu_text("అ  ,   ఆ."))

    def test_strips_zero_width_joiners(self) -> None:
        self.assertEqual("కేర్కు", normalize_telugu_text("కేర్\u200cకు"))
        self.assertEqual("కక", normalize_telugu_text("క\u200dక"))
        self.assertEqual("కేర్కు", validate_telugu_text("కేర్\u200cకు"))

    def test_empty_text_rejected(self) -> None:
        for text in ("", "   ", "\u200c", "\u200d"):
            with self.assertRaises(ValueError):
                validate_telugu_text(text)

    def test_latin_letters_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "English/Latin"):
            validate_telugu_text("hello")
        with self.assertRaisesRegex(ValueError, "English/Latin"):
            validate_telugu_text("నమస్కారం hello")

    def test_digits_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Numbers are not supported"):
            validate_telugu_text("నమస్కారం 123")
        with self.assertRaisesRegex(ValueError, "Numbers are not supported"):
            validate_telugu_text("నమస్కారం ౧")

    def test_other_scripts_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Only Telugu script"):
            validate_telugu_text("नमस्ते")

    def test_unsupported_punctuation_rejected(self) -> None:
        for text in ("నమస్కారం;", "నమస్కారం:", "నమస్కారం।", "నమస్కారం-"):
            with self.assertRaisesRegex(ValueError, "Unsupported punctuation"):
                validate_telugu_text(text)

    def test_unsupported_symbols_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported character"):
            validate_telugu_text("నమస్కారం😀")
        with self.assertRaisesRegex(ValueError, "Unsupported character"):
            validate_telugu_text("నమస్కారం$")
        with self.assertRaisesRegex(ValueError, "Unsupported punctuation"):
            validate_telugu_text("నమస్కారం#")

    def test_requires_at_least_one_telugu_character(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least one Telugu"):
            validate_telugu_text(".,?!")


class TestTeluguG2P(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.table = load_phone_table(_official_tokenizer_path())

    def test_simple_sentence_phones_and_ids(self) -> None:
        text = "అవును."
        phones = text_to_phones(text)
        self.assertEqual(
            ["<bos>", "a", "w", "u", "n", "u", ".", "<eos>"],
            phones,
        )
        self.assertEqual(
            [1, 8, 51, 12, 42, 12, 5, 2],
            text_to_token_ids(text, self.table),
        )

    def test_official_sample_sentence(self) -> None:
        text = "మీ రీఫండ్ ఐదు పని దినాలలో మీ ఖాతాలో జమ అవుతుంది."
        phones = text_to_phones(text)
        token_ids = text_to_token_ids(text, self.table)

        self.assertEqual("<bos>", phones[0])
        self.assertEqual("<eos>", phones[-1])
        self.assertIn("_", phones)
        self.assertEqual(len(phones), len(token_ids))
        self.assertGreater(len(token_ids), 10)

        for phone, token_id in zip(phones, token_ids):
            self.assertGreaterEqual(token_id, 0)
            self.assertLess(token_id, 65)
            self.assertEqual(phone, self.table.phones[token_id])

    def test_known_words(self) -> None:
        cases = {
            "మీ": ["<bos>", "m", "ii", "<eos>"],
            "రీఫండ్": ["<bos>", "r", "ii", "ph", "a", "nx", "dx", "<eos>"],
            "ఖాతాలో": ["<bos>", "kh", "aa", "t", "aa", "l", "oo", "<eos>"],
            "ఐదు": ["<bos>", "ai", "d", "u", "<eos>"],
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(expected, text_to_phones(text))

    def test_zero_width_joiner_text(self) -> None:
        phones = text_to_phones("కేర్\u200cకు")
        self.assertEqual(
            ["<bos>", "k", "ee", "r", "k", "u", "<eos>"],
            phones,
        )

    def test_virama_and_conjunct(self) -> None:
        phones = text_to_phones("నమస్కారం.")
        self.assertEqual("<bos>", phones[0])
        self.assertEqual("<eos>", phones[-1])
        self.assertIn("k", phones)
        self.assertIn("s", phones)
        # Anusvara before a stop resolves to the homorganic nasal (official
        # Viswam front end), not a bare nasal-vowel marker.
        self.assertIn("m", phones)

    def test_punctuation_is_preserved_once(self) -> None:
        self.assertEqual(
            ["<bos>", "a", "w", "u", "n", "u", ".", "<eos>"],
            text_to_phones("అవును.."),
        )

    def test_unknown_telugu_letter_is_rejected(self) -> None:
        with self.assertRaisesRegex(TeluguG2PError, "not supported"):
            text_to_phones("ఴ")


if __name__ == "__main__":
    unittest.main()
