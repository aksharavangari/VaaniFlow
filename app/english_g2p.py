"""English grapheme-to-phone frontend for Vachik Spanda English.

Uses espeak-ng for phonemization and maps IPA output to the Vachik Spanda
English tokenizer phone inventory. This is a pragmatic integration frontend;
it is not a perfect reproduction of the official vachik package's misaki-based
pipeline.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import unicodedata
from typing import List

import numpy as np

ENGLISH_PHONES: List[str] = [
    "<pad>", "<bos>", "<eos>", "_", ",", ".", "?", "!",
    "a", "aa", "i", "ii", "u", "uu", "e", "ee", "o", "oo", "ae", "ao", "ai", "au", "~",
    "k", "kh", "g", "gh", "ng",
    "c", "ch", "j", "jh", "nj",
    "tx", "txh", "dx", "dxh", "nx",
    "t", "th", "d", "dh", "n",
    "p", "ph", "b", "bh", "m",
    "y", "r", "l", "w",
    "sh", "sx", "s", "h",
    "lx", "rx", "q", "x", "gq", "z", "f", "rr", "rrh",
    "en_ə", "en_ɪ", "en_ɛ", "en_æ", "en_ʌ", "en_ɔ", "en_ɑ", "en_ʊ", "en_ɜ", "en_ɐ",
    "en_ᵊ", "en_ᵻ", "en_A", "en_I", "en_O", "en_W", "en_Y", "en_ɹ", "en_ð", "en_θ",
    "en_v", "en_ʒ", "en_T", "en_ˈ", "en_ˌ",
]
EN_PHONE2ID = {p: i for i, p in enumerate(ENGLISH_PHONES)}

LATIN_RE = re.compile(r"[A-Za-z]")
DIGIT_RE = re.compile(r"[0-9]")

# Punctuation mapping to model tokens
PUNCT_MAP = {
    ",": ",", ".": ".", "?": "?", "!": "!",
    "…": ".", ";": ",", ":": ",",
    "“": None, "”": None, '"': None, "'": None, "'": None, "'": None,
    "(": None, ")": None, "[": None, "]": None, "{": None, "}": None,
    "-": None, "–": None, "—": None,
}


# Characters that are safe to pass through to espeak-ng after normalization.
# espeak-ng already pronounces digits, "&", "%", "@", "$" etc. correctly; we
# expand the ambiguous ones explicitly below and accept the rest verbatim.
ALLOWED_SYMBOLS = frozenset("&%@+$#=/:;°\"'()-")

# Abbreviations espeak-ng renders poorly in isolation.  Each maps to a phrase
# with unambiguous pronunciation.  Case-insensitive, word-boundary matched.
ABBREVIATION_MAP = {
    "i.e.": "that is",
    "e.g.": "for example",
    "vs.": "versus",
    "approx.": "approximately",
    "no.": "number",
    "prof.": "professor",
    "sr.": "senior",
    "jr.": "junior",
    "dept.": "department",
    "govt.": "government",
    "inc.": "incorporated",
    "ltd.": "limited",
    "co.": "company",
    "est.": "established",
    "min.": "minimum",
    "max.": "maximum",
    "fig.": "figure",
}

SYMBOL_MAP = {
    "&": " and ",
    "%": " percent ",
    "@": " at ",
    "+": " plus ",
    "#": " number ",
    "$": " dollars ",
    "°": " degrees ",
    "=": " equals ",
}

_ONES = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
    "sixteen", "seventeen", "eighteen", "nineteen",
]
_TENS = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy",
    "eighty", "ninety",
]
_ORDINAL_OVERRIDES = {
    "one": "first", "two": "second", "three": "third", "four": "fourth",
    "five": "fifth", "six": "sixth", "seven": "seventh", "eight": "eighth",
    "nine": "ninth", "ten": "tenth", "eleven": "eleventh", "twelve": "twelfth",
}
_SCALES = ((1_000_000_000, "billion"), (1_000_000, "million"), (1_000, "thousand"))


def _under_thousand(value: int) -> str:
    words: List[str] = []
    if value >= 100:
        words.append(f"{_ONES[value // 100]} hundred")
        value %= 100
    if value >= 20:
        words.append(_TENS[value // 10])
        if value % 10:
            words.append(_ONES[value % 10])
    elif value > 0 or not words:
        words.append(_ONES[value])
    return " ".join(words)


def _integer_to_words(value: int) -> str:
    if value == 0:
        return "zero"
    words: List[str] = []
    for scale, name in _SCALES:
        if value >= scale:
            words.append(f"{_under_thousand(value // scale)} {name}")
            value %= scale
    if value > 0 or not words:
        words.append(_under_thousand(value))
    return " ".join(words)


def _ordinal_to_words(value: int) -> str:
    words = _integer_to_words(value).split()
    last = words[-1]
    if last in _ORDINAL_OVERRIDES:
        words[-1] = _ORDINAL_OVERRIDES[last]
    elif last in ("hundred", "thousand", "million", "billion"):
        words.append("th")
    else:
        words.append("th")
    return " ".join(words)


def _number_text_to_words(token: str) -> str:
    sign = ""
    if token.startswith("-"):
        sign = "minus "
        token = token[1:]
    parts = token.split(".")
    if len(parts) == 1:
        return f"{sign}{_integer_to_words(int(parts[0]))}"
    integer, fraction = parts
    digit_words = " ".join(_ONES[int(ch)] for ch in fraction)
    return f"{sign}{_integer_to_words(int(integer))} point {digit_words}"


def _expand_number(match: "re.Match[str]") -> str:
    return _number_text_to_words(match.group(0))


def _expand_tokens(text: str) -> str:
    """Expand numbers, ordinals, times and ambiguous abbreviations to words."""

    def ordinal(match: "re.Match[str]") -> str:
        return _ordinal_to_words(int(match.group(1)))

    def time_of_day(match: "re.Match[str]") -> str:
        hour, minute = int(match.group(1)), int(match.group(2))
        return f"{_integer_to_words(hour)} {_integer_to_words(minute)}"

    # Times and currency first so their values are not split into two numbers.
    def currency(match: "re.Match[str]") -> str:
        return f"{_number_text_to_words(match.group(1))} dollars"

    text = re.sub(r"\$(\d+(?:\.\d+)?)", currency, text)
    text = re.sub(r"\b(\d{1,2}):(\d{2})\b", time_of_day, text)
    text = re.sub(r"\b(\d+)(st|nd|rd|th)\b", ordinal, text, flags=re.IGNORECASE)
    text = re.sub(r"-?\d+(?:\.\d+)+", _expand_number, text)
    text = re.sub(r"-?\d+", _expand_number, text)

    for abbreviation, expansion in ABBREVIATION_MAP.items():
        text = re.sub(
            rf"\b{re.escape(abbreviation)}(?=\s|$|[,.!?])",
            expansion,
            text,
            flags=re.IGNORECASE,
        )

    for symbol, expansion in SYMBOL_MAP.items():
        text = text.replace(symbol, expansion)
    return text


def normalize_english_text(text: str) -> str:
    text = text.replace("\u200c", "").replace("\u200d", "")
    text = text.replace(""", '"').replace(""", '"').replace("'", "'").replace("'", "'")
    text = text.replace("–", "-").replace("—", "-")
    text = _expand_tokens(text)
    text = re.sub(r"\s+", " ", text).strip()
    return unicodedata.normalize("NFC", text)


def validate_english_text(text: str, max_chars: int = 500) -> None:
    if not text or not text.strip():
        raise ValueError("Please enter English text.")
    if len(text) > max_chars:
        raise ValueError(f"Text is too long. Maximum {max_chars} characters.")
    # Digits and common symbols are normalized to spoken words before synthesis.
    for ch in text:
        if ch.isspace():
            continue
        if ch in PUNCT_MAP or ch in ALLOWED_SYMBOLS:
            continue
        if LATIN_RE.match(ch) or ch.isdigit():
            continue
        cat = unicodedata.category(ch)
        if cat.startswith("Z"):
            continue
        raise ValueError(f"Unsupported character for this English model: {ch!r}. Please use English text.")


def _espeak_ipa(text: str) -> str:
    if shutil.which("espeak-ng") is None:
        raise RuntimeError(
            "English synthesis requires the 'espeak-ng' system package, but it was not found in PATH. "
            "Install espeak-ng (e.g. apt-get install -y espeak-ng) and restart the application."
        )
    try:
        out = subprocess.check_output(
            ["espeak-ng", "-q", "--ipa=3", "-v", "en-us", text],
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except Exception as e:
        try:
            out = subprocess.check_output(
                ["espeak-ng", "-q", "--ipa", "-v", "en-us", text],
                stderr=subprocess.DEVNULL,
                text=True,
            )
        except Exception as e2:
            raise RuntimeError(f"espeak-ng failed to phonemize English text: {e2}") from e2
    # normalize whitespace but preserve word breaks
    out = out.replace("\n", " ").replace("\r", " ")
    out = re.sub(r"\s+", " ", out).strip()
    return out


# Order matters: longer sequences first
IPA_MAP = [
    ("tʃ", "ch"),
    ("dʒ", "j"),
    ("aɪ", "en_I"),
    ("eɪ", "en_A"),
    ("oʊ", "en_O"),
    ("əʊ", "en_O"),
    ("aʊ", "en_W"),
    ("ɔɪ", "en_Y"),
    ("ɝ", "en_ɜ"),
    ("ɚ", "en_ə"),
    ("ɜː", "en_ɜ"),
    ("ɜ", "en_ɜ"),
    ("ə", "en_ə"),
    ("ɪ", "en_ɪ"),
    ("ɛ", "en_ɛ"),
    ("æ", "en_æ"),
    ("ʌ", "en_ʌ"),
    ("ɔː", "en_ɔ"),
    ("ɔ", "en_ɔ"),
    ("ɑː", "en_ɑ"),
    ("ɑ", "en_ɑ"),
    ("ɒ", "en_ɑ"),
    ("ʊ", "en_ʊ"),
    ("uː", "uu"),
    ("iː", "ii"),
    ("eː", "ee"),
    ("oː", "oo"),
    ("ɐ", "en_ɐ"),
    ("ᵻ", "en_ᵻ"),
    ("ᵊ", "en_ᵊ"),
    ("ɹ", "en_ɹ"),
    ("r", "en_ɹ"),
    ("ð", "en_ð"),
    ("θ", "en_θ"),
    ("ʒ", "en_ʒ"),
    ("ʃ", "sh"),
    ("ŋ", "ng"),
    ("ɡ", "g"),
    ("g", "g"),
    ("k", "k"),
    ("p", "p"),
    ("b", "b"),
    ("t", "t"),
    ("d", "d"),
    ("f", "f"),
    ("v", "en_v"),
    ("s", "s"),
    ("z", "z"),
    ("h", "h"),
    ("m", "m"),
    ("n", "n"),
    ("l", "l"),
    ("w", "w"),
    ("j", "y"),
    ("i", "ii"),
    ("u", "uu"),
    ("e", "ee"),
    ("o", "oo"),
    ("a", "aa"),
    ("ˈ", "en_ˈ"),
    ("ˌ", "en_ˌ"),
    (".", "."),
    (",", ","),
    ("?", "?"),
    ("!", "!"),
    (" ", "_"),
]


def _map_ipa_to_phones(ipa: str) -> List[str]:
    out: List[str] = []
    i = 0
    s = ipa
    # remove length marks and tie bars we don't model
    s = s.replace("ː", "").replace("ˑ", "").replace("͡", "").replace("̩", "").replace("̥", "")
    s = s.replace("ɾ", "d")  # American tap/flap is closer to a quick /d/
    while i < len(s):
        ch = s[i]
        if ch in "\u200b\u200c\u200d":
            i += 1
            continue
        matched = False
        for src, dst in IPA_MAP:
            if s.startswith(src, i):
                if dst == "_":
                    if out and out[-1] != "_":
                        out.append("_")
                elif dst in EN_PHONE2ID:
                    out.append(dst)
                # else ignore unknown mapped token
                i += len(src)
                matched = True
                break
        if matched:
            continue
        # skip unknown IPA chars
        i += 1
    # collapse multiple spaces
    cleaned = []
    for p in out:
        if p == "_" and (not cleaned or cleaned[-1] == "_"):
            continue
        cleaned.append(p)
    if cleaned and cleaned[-1] == "_":
        cleaned.pop()
    return cleaned


def text_to_phones_english(text: str) -> List[str]:
    text = normalize_english_text(text)
    # split by punctuation we want to preserve as tokens
    parts = re.split(r"([,.!?])", text)
    phones: List[str] = ["<bos>"]
    for part in parts:
        if not part:
            continue
        if part in ",.!?":
            if phones and phones[-1] == "_":
                phones.pop()
            phones.append(part)
            continue
        part = part.strip()
        if not part:
            continue
        ipa = _espeak_ipa(part)
        mapped = _map_ipa_to_phones(ipa)
        if mapped:
            if phones and phones[-1] not in ("<bos>", ",", ".", "?", "!"):
                phones.append("_")
            phones.extend(mapped)
    if phones and phones[-1] == "_":
        phones.pop()
    if not phones or phones == ["<bos>"]:
        raise ValueError("No speakable English text found.")
    phones.append("<eos>")
    return phones


def english_text_to_ids(text: str, max_chars: int = 500):
    validate_english_text(text, max_chars=max_chars)
    phones = text_to_phones_english(text)
    ids = []
    for p in phones:
        if p in EN_PHONE2ID:
            ids.append(EN_PHONE2ID[p])
    if not ids:
        raise ValueError("Could not convert English text to model tokens.")
    return np.array(ids, dtype=np.int64), phones
