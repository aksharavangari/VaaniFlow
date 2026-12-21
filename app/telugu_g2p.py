"""Independent Telugu grapheme-to-phone front end for the Vachik Spanda model.

The official model repository publishes only a phone inventory (``tokenizer.json``)
and the four ONNX graphs. It does not publish Telugu grapheme-to-phone rules.
This module therefore implements a small, deterministic Telugu front end using
the official phone inventory as the contract.

The mapping is intentionally conservative: text that cannot be represented by
the model's phone set is rejected with a clear error instead of being guessed.

This module does not run ONNX inference and is not connected to the API yet.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

TELUGU_MODEL_ID = "viswamaicoe/vachik-spanda-telugu-callcentre-5M"
TOKENIZER_FILENAME = "tokenizer.json"

# The official tokenizer documents these four punctuation phones.
ALLOWED_PUNCTUATION = frozenset(".,?!")

# Telugu Unicode block.
TELUGU_START = 0x0C00
TELUGU_END = 0x0C7F

# Telugu combining characters.
VIRAMA = "\u0c4d"
ANUSVARA = "\u0c02"
VISARGA = "\u0c03"
CANDRABINDU = "\u0c01"
NUKTA = "\u0c3c"

# Zero-width characters are formatting controls, not pronunciation. They are
# stripped before validation so ordinary Telugu text containing them is usable.
ZERO_WIDTH_CHARS = ("\u200c", "\u200d")

PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
SPACE = "_"

# Independent vowels.
INDEPENDENT_VOWELS: Dict[str, Tuple[str, ...]] = {
    "\u0c05": ("a",),      # అ
    "\u0c06": ("aa",),     # ఆ
    "\u0c07": ("i",),      # ఇ
    "\u0c08": ("ii",),     # ఈ
    "\u0c09": ("u",),      # ఉ
    "\u0c0a": ("uu",),     # ఊ
    "\u0c0b": ("rr",),     # ఋ
    "\u0c60": ("rrh",),    # ౠ
    "\u0c0e": ("e",),      # ఎ
    "\u0c0f": ("ee",),     # ఏ
    "\u0c10": ("ai",),     # ఐ
    "\u0c12": ("o",),      # ఒ
    "\u0c13": ("oo",),     # ఓ
    "\u0c14": ("au",),     # ఔ
    "\u0c0d": ("ae",),     # ఍ (archaic; closest phone in the inventory)
}

# Telugu vowel signs (dependent vowels).
VOWEL_SIGNS: Dict[str, Tuple[str, ...]] = {
    "\u0c3e": ("aa",),     # ా
    "\u0c3f": ("i",),      # ి
    "\u0c40": ("ii",),     # ీ
    "\u0c41": ("u",),      # ు
    "\u0c42": ("uu",),     # ూ
    "\u0c43": ("rr",),     # ృ
    "\u0c44": ("rrh",),    # ౄ
    "\u0c46": ("e",),      # ె
    "\u0c47": ("ee",),     # ే
    "\u0c48": ("ai",),     # ై
    "\u0c4a": ("o",),      # ొ
    "\u0c4b": ("oo",),     # ో
    "\u0c4c": ("au",),     # ౌ
}

# Combining length marks carry no independent phone in this inventory.
IGNORED_COMBINING_MARKS = frozenset(("\u0c55", "\u0c56"))

# Consonants. The base form carries the inherent vowel ``a`` unless a virama or
# a dependent vowel sign follows.
CONSONANTS: Dict[str, Tuple[str, ...]] = {
    "\u0c15": ("k",),      # క
    "\u0c16": ("kh",),     # ఖ
    "\u0c17": ("g",),      # గ
    "\u0c18": ("gh",),     # ఘ
    "\u0c19": ("ng",),     # ఙ
    "\u0c1a": ("c",),      # చ
    "\u0c1b": ("ch",),     # ఛ
    "\u0c1c": ("j",),      # జ
    "\u0c1d": ("jh",),     # ఝ
    "\u0c1e": ("nj",),     # ఞ
    "\u0c1f": ("tx",),     # ట
    "\u0c20": ("txh",),    # ఠ
    "\u0c21": ("dx",),     # డ
    "\u0c22": ("dxh",),    # ఢ
    "\u0c23": ("nx",),     # ణ
    "\u0c24": ("t",),      # త
    "\u0c25": ("th",),     # థ
    "\u0c26": ("d",),      # ద
    "\u0c27": ("dh",),     # ధ
    "\u0c28": ("n",),      # న
    "\u0c2a": ("p",),      # ప
    "\u0c2b": ("ph",),     # ఫ
    "\u0c2c": ("b",),      # బ
    "\u0c2d": ("bh",),     # భ
    "\u0c2e": ("m",),      # మ
    "\u0c2f": ("y",),      # య
    "\u0c30": ("r",),      # ర
    "\u0c32": ("l",),      # ల
    "\u0c35": ("w",),      # వ
    "\u0c36": ("sh",),     # శ
    "\u0c37": ("sx",),     # ష
    "\u0c38": ("s",),      # స
    "\u0c39": ("h",),      # హ
    "\u0c33": ("lx",),     # ళ
    "\u0c31": ("rx",),     # ఱ
}

# Nukta combinations used for loanword sounds. These targets are part of the
# official phone inventory; the exact mapping is an implementation assumption.
NUKTA_MAP: Dict[str, Tuple[str, ...]] = {
    "\u0c15": ("q",),      # క఼
    "\u0c16": ("x",),      # ఖ఼
    "\u0c17": ("gq",),     # గ఼
    "\u0c1c": ("z",),      # జ఼
    "\u0c21": ("dx",),     # డ఼
    "\u0c22": ("dxh",),    # ఢ఼
    "\u0c2b": ("f",),      # ఫ఼
}

# Every phone this front end can emit. Checked against tokenizer.json when the
# table is loaded so a typo cannot silently produce an out-of-vocabulary ID.
EMITTED_PHONES = frozenset(
    {PAD, BOS, EOS, SPACE}
    | set(ALLOWED_PUNCTUATION)
    | {phone for value in INDEPENDENT_VOWELS.values() for phone in value}
    | {phone for value in VOWEL_SIGNS.values() for phone in value}
    | {phone for value in CONSONANTS.values() for phone in value}
    | {phone for value in NUKTA_MAP.values() for phone in value}
)


class TeluguG2PError(ValueError):
    """Raised when text cannot be converted to the model's phone inventory."""


@dataclass(frozen=True)
class PhoneTable:
    """The official ``tokenizer.json`` phone inventory."""

    phones: Tuple[str, ...]
    phone_to_id: Mapping[str, int]
    spoken_ids: Tuple[int, ...]
    skip_ids: Tuple[int, ...]

    def id_for(self, phone: str) -> int:
        try:
            return self.phone_to_id[phone]
        except KeyError as exc:
            raise TeluguG2PError(
                f"Phone {phone!r} is not present in the official tokenizer."
            ) from exc

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "PhoneTable":
        if data.get("type") != "vachik-phones":
            raise TeluguG2PError(
                "Unsupported tokenizer type; expected 'vachik-phones'."
            )

        raw_phones = data.get("phones")
        if not isinstance(raw_phones, list) or not all(
            isinstance(p, str) for p in raw_phones
        ):
            raise TeluguG2PError("tokenizer.json has an invalid 'phones' list.")

        phones = tuple(raw_phones)
        if len(phones) != 65:
            raise TeluguG2PError(
                f"Expected 65 phones in the official tokenizer, found {len(phones)}."
            )
        if len(set(phones)) != len(phones):
            raise TeluguG2PError("tokenizer.json contains duplicate phone names.")

        phone_to_id = {phone: i for i, phone in enumerate(phones)}

        # Verify the documented special IDs instead of trusting list order.
        expected = {PAD: 0, BOS: 1, EOS: 2, SPACE: 3, ",": 4, ".": 5, "?": 6, "!": 7}
        for phone, expected_id in expected.items():
            actual = phone_to_id.get(phone)
            if actual != expected_id:
                raise TeluguG2PError(
                    f"Phone {phone!r} has ID {actual}, expected {expected_id}."
                )

        spoken_ids = tuple(int(i) for i in data.get("spoken_ids", ()))
        skip_ids = tuple(int(i) for i in data.get("skip_ids", ()))
        if spoken_ids != tuple(range(8, 65)):
            raise TeluguG2PError("Unexpected 'spoken_ids' in tokenizer.json.")
        if skip_ids != tuple(range(1, 8)):
            raise TeluguG2PError("Unexpected 'skip_ids' in tokenizer.json.")

        missing = EMITTED_PHONES - set(phones)
        if missing:
            raise TeluguG2PError(
                "The Telugu front end would emit phones absent from tokenizer.json: "
                + ", ".join(sorted(missing))
            )

        return cls(
            phones=phones,
            phone_to_id=phone_to_id,
            spoken_ids=spoken_ids,
            skip_ids=skip_ids,
        )

    @classmethod
    def from_file(cls, path: str | Path) -> "PhoneTable":
        path = Path(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise TeluguG2PError(
                f"Could not read the official tokenizer at {path}."
            ) from exc
        if not isinstance(data, dict):
            raise TeluguG2PError("tokenizer.json must contain a JSON object.")
        return cls.from_dict(data)


@lru_cache(maxsize=None)
def _load_phone_table_cached(path: str) -> PhoneTable:
    return PhoneTable.from_file(path)


def _default_tokenizer_path() -> Path:
    """Locate the official tokenizer in the Hugging Face cache.

    ``VAANIFLOW_TOKENIZER_JSON`` can override the path for tests or offline use.
    The tokenizer is metadata only; no ONNX weights are fetched here.
    """

    override = os.environ.get("VAANIFLOW_TOKENIZER_JSON")
    if override:
        return Path(override).expanduser()

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover - dependency is pinned
        raise TeluguG2PError(
            "huggingface_hub is required to locate the official tokenizer."
        ) from exc

    try:
        return Path(
            hf_hub_download(
                repo_id=TELUGU_MODEL_ID,
                filename=TOKENIZER_FILENAME,
                local_files_only=True,
            )
        )
    except Exception:
        # Fall back to a normal cache-aware download if the file is not cached.
        try:
            return Path(
                hf_hub_download(
                    repo_id=TELUGU_MODEL_ID,
                    filename=TOKENIZER_FILENAME,
                )
            )
        except Exception as exc:
            raise TeluguG2PError(
                "Could not locate the official tokenizer.json. Run Phase 1 model "
                "download first or set VAANIFLOW_TOKENIZER_JSON."
            ) from exc


def load_phone_table(path: Optional[str | Path] = None) -> PhoneTable:
    """Load and verify the official phone inventory."""

    resolved = Path(path).expanduser() if path is not None else _default_tokenizer_path()
    return _load_phone_table_cached(str(resolved.resolve()))


def _is_telugu_letter_or_mark(ch: str) -> bool:
    if not (TELUGU_START <= ord(ch) <= TELUGU_END):
        return False
    return unicodedata.category(ch)[0] in ("L", "M")


def normalize_telugu_text(text: str) -> str:
    """Normalize text before validation and G2P.

    Zero-width joiners/non-joiners are removed first, then the text is NFC
    normalized and whitespace is collapsed. Unsupported symbols are not
    silently rewritten.
    """

    if text is None:
        raise ValueError("Please enter some Telugu text to synthesize.")

    for ch in ZERO_WIDTH_CHARS:
        text = text.replace(ch, "")

    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def validate_telugu_text(text: str) -> str:
    """Validate and normalize Telugu input.

    Returns the normalized text. Raises ``ValueError`` (or the more specific
    ``TeluguG2PError``) when the input cannot be pronounced by this model.
    """

    normalized = normalize_telugu_text(text)
    if not normalized:
        raise ValueError("Please enter some Telugu text to synthesize.")

    has_telugu = False

    for ch in normalized:
        if ch.isspace():
            continue

        category = unicodedata.category(ch)

        if category == "Nd" or ch.isdigit():
            raise ValueError(
                "Numbers are not supported. Please write numbers, dates and "
                "amounts as Telugu words."
            )

        if _is_telugu_letter_or_mark(ch):
            has_telugu = True
            continue

        if ch in ALLOWED_PUNCTUATION:
            continue

        if category.startswith("L"):
            name = unicodedata.name(ch, "")
            if name.startswith("LATIN"):
                raise ValueError(
                    "English/Latin letters are not supported. Please use Telugu script."
                )
            raise ValueError(
                "Only Telugu script is supported in this version. "
                "Please use Telugu characters."
            )

        if category.startswith("P"):
            raise ValueError(
                f"Unsupported punctuation {ch!r}. Only .,?! are supported."
            )

        raise ValueError(
            f"Unsupported character {ch!r}. Please use standard Telugu script "
            "and ordinary punctuation (.,?!)."
        )

    if not has_telugu:
        raise ValueError("Please enter at least one Telugu character.")

    return normalized


# Homorganic nasal for a Telugu anusvara before a stop/affricate.  Matches the
# official Viswam ``vachik`` front end; otherwise the anusvara is /m/.
HOMORGANIC_TELUGU: Dict[str, str] = {}
for _nasal, _group in (
    ("ng", "k kh g gh q x gq"),
    ("nj", "c ch j jh z"),
    ("nx", "tx txh dx dxh rr rrh"),
    ("n", "t th d dh"),
    ("m", "p ph b bh f"),
):
    for _consonant in _group.split():
        HOMORGANIC_TELUGU[_consonant] = _nasal


def _telugu_nasal_phone(chars: Sequence[str], index: int) -> str:
    """Resolve an anusvara using the official homorganic-nasal rule."""

    for ch in chars[index + 1 :]:
        if ch in IGNORED_COMBINING_MARKS or ch in (VIRAMA, ANUSVARA, CANDRABINDU, VISARGA):
            continue
        if ch in VOWEL_SIGNS or ch in INDEPENDENT_VOWELS:
            return "m"
        if ch in CONSONANTS:
            return HOMORGANIC_TELUGU.get(CONSONANTS[ch][0], "m")
    return "m"


def _append_nasal_or_visarga(
    chars: Sequence[str],
    index: int,
    phones: List[str],
) -> int:
    """Consume anusvara/visarga/candrabindu and append the matching phone."""

    while index < len(chars) and chars[index] in (
        ANUSVARA,
        VISARGA,
        CANDRABINDU,
    ):
        if chars[index] == VISARGA:
            phones.append("h")
        else:
            phones.append(_telugu_nasal_phone(chars, index))
        index += 1
    return index


def text_to_phones(text: str) -> List[str]:
    """Convert Telugu text to the official phone sequence.

    The returned sequence starts with ``<bos>`` and ends with ``<eos>``.
    """

    normalized = validate_telugu_text(text)
    chars = list(normalized)
    phones: List[str] = [BOS]
    index = 0

    while index < len(chars):
        ch = chars[index]

        if ch.isspace():
            # The official front end does not emit a word-break after a
            # punctuation token; the punctuation itself carries the pause.
            if phones and phones[-1] not in (BOS, SPACE) and phones[-1] not in ALLOWED_PUNCTUATION:
                phones.append(SPACE)
            index += 1
            continue

        if ch in ALLOWED_PUNCTUATION:
            if phones and phones[-1] == SPACE:
                phones.pop()
            if not phones or phones[-1] != ch:
                phones.append(ch)
            index += 1
            continue

        if ch in IGNORED_COMBINING_MARKS:
            index += 1
            continue

        if ch in INDEPENDENT_VOWELS:
            phones.extend(INDEPENDENT_VOWELS[ch])
            index += 1
            index = _append_nasal_or_visarga(chars, index, phones)
            continue

        if ch in CONSONANTS:
            base = CONSONANTS[ch]
            index += 1

            if index < len(chars) and chars[index] == NUKTA:
                base = NUKTA_MAP.get(ch)
                if base is None:
                    raise TeluguG2PError(
                        f"Nukta is not supported after {ch!r} for this model."
                    )
                index += 1

            if index < len(chars) and chars[index] == VIRAMA:
                index += 1
                # A conjunct emits only the consonant; the next consonant is
                # handled by the next loop iteration.
                phones.extend(base)
                continue

            if index < len(chars) and chars[index] in VOWEL_SIGNS:
                vowel = VOWEL_SIGNS[chars[index]]
                index += 1
            else:
                vowel = ("a",)

            phones.extend(base)
            phones.extend(vowel)
            index = _append_nasal_or_visarga(chars, index, phones)
            continue

        if ch in (ANUSVARA, CANDRABINDU):
            phones.append(_telugu_nasal_phone(chars, index))
            index += 1
            continue

        if ch == VISARGA:
            phones.append("h")
            index += 1
            continue

        if ch == VIRAMA:
            raise TeluguG2PError(
                "A virama (halant) must follow a consonant and cannot appear alone."
            )

        if ch == NUKTA:
            raise TeluguG2PError(
                "A nukta must follow a consonant and cannot appear alone."
            )

        if _is_telugu_letter_or_mark(ch):
            raise TeluguG2PError(
                f"Telugu character {ch!r} is not supported by the model's phone set."
            )

        raise TeluguG2PError(
            f"Unsupported character {ch!r}. Please use standard Telugu script "
            "and ordinary punctuation (.,?!)."
        )

    if phones and phones[-1] == SPACE:
        phones.pop()

    if len(phones) == 1:
        raise TeluguG2PError("No speakable Telugu text found.")

    phones.append(EOS)
    return phones


def phones_to_ids(
    phones: Sequence[str],
    table: Optional[PhoneTable] = None,
) -> List[int]:
    """Map a phone sequence to official token IDs."""

    table = table or load_phone_table()
    return [table.id_for(phone) for phone in phones]


def text_to_token_ids(
    text: str,
    table: Optional[PhoneTable] = None,
) -> List[int]:
    """Convert Telugu text to official token IDs."""

    table = table or load_phone_table()
    return phones_to_ids(text_to_phones(text), table)


__all__ = [
    "ALLOWED_PUNCTUATION",
    "PhoneTable",
    "TELUGU_MODEL_ID",
    "TeluguG2PError",
    "load_phone_table",
    "normalize_telugu_text",
    "phones_to_ids",
    "text_to_phones",
    "text_to_token_ids",
    "validate_telugu_text",
]
