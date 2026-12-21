"""Deterministic Devanagari grapheme-to-phone front end for the Vachik Spanda Hindi model.

The official Vachik Spanda Hindi 5M repository publishes the four ONNX graphs and
the Hindi tokenizer (``tokenizer.json``, a 65-phone inventory identical to the
Telugu model).  The official runtime package that normalises Devanagari text into
those phones is not available in this environment, so this module implements a small
deterministic Devanagari front end against the official Hindi tokenizer contract.

The front end is deliberately conservative: text that cannot be represented by the
official Hindi phone inventory is rejected with a clear error instead of being
guessed.

This module does not run ONNX inference and is not connected to the API yet.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .telugu_g2p import (
    ALLOWED_PUNCTUATION,
    BOS,
    EOS,
    PAD,
    SPACE,
)

HINDI_MODEL_ID = "viswamaicoe/vachik-spanda-hindi-5M"
TOKENIZER_FILENAME = "tokenizer.json"

# Devanagari Unicode block.
HINDI_START = 0x0900
HINDI_END = 0x097F

# Devanagari independent vowels and their phones in the official Hindi inventory.
# Vowel phone mappings match the official Viswam ``vachik`` Devanagari table.
INDEPENDENT_VOWELS: Dict[str, Tuple[str, ...]] = {
    "\u0905": ("a",),      # अ
    "\u0906": ("aa",),     # आ
    "\u0907": ("i",),      # इ
    "\u0908": ("ii",),     # ई
    "\u0909": ("u",),      # उ
    "\u090a": ("uu",),     # ऊ
    "\u090b": ("r", "i"),  # ऋ
    "\u090d": ("ae",),     # ऍ
    "\u090e": ("e",),      # ऎ
    "\u090f": ("ee",),     # ए
    "\u0910": ("ae",),     # ऐ
    "\u0912": ("o",),      # ऒ
    "\u0913": ("oo",),     # ओ
    "\u0914": ("ao",),     # औ
}

# Devanagari vowel signs (matras) and the phones they produce.
VOWEL_SIGNS: Dict[str, Tuple[str, ...]] = {
    "\u093e": ("aa",),     # ा
    "\u093f": ("i",),      # ि
    "\u0940": ("ii",),     # ी
    "\u0941": ("u",),      # ु
    "\u0942": ("uu",),     # ू
    "\u0943": ("r", "i"),  # ृ
    "\u0945": ("ae",),     # ॅ
    "\u0946": ("e",),      # ॆ
    "\u0947": ("ee",),     # े
    "\u0948": ("ae",),     # ै
    "\u0949": ("ao",),     # ॉ
    "\u094a": ("o",),      # ॊ
    "\u094b": ("oo",),     # ो
    "\u094c": ("ao",),     # ौ
}

# Devanagari consonants. The base form carries the inherent vowel ``a`` unless a
# matra or the virama (halant) follows.
CONSONANTS: Dict[str, Tuple[str, ...]] = {
    "\u0915": ("k",),      # क
    "\u0916": ("kh",),     # ख
    "\u0917": ("g",),      # ग
    "\u0918": ("gh",),     # घ
    "\u0919": ("ng",),     # ङ
    "\u091a": ("c",),      # च
    "\u091b": ("ch",),     # छ
    "\u091c": ("j",),      # ज
    "\u091d": ("jh",),     # झ
    "\u091e": ("nj",),     # ञ
    "\u091f": ("tx",),     # ट
    "\u0920": ("txh",),    # ठ
    "\u0921": ("dx",),     # ड
    "\u0922": ("dxh",),    # ढ
    "\u0923": ("nx",),     # ण
    "\u0924": ("t",),      # त
    "\u0925": ("th",),     # थ
    "\u0926": ("d",),      # द
    "\u0927": ("dh",),     # ध
    "\u0928": ("n",),      # न
    "\u092a": ("p",),      # प
    "\u092b": ("ph",),     # फ
    "\u092c": ("b",),      # ब
    "\u092d": ("bh",),     # भ
    "\u092e": ("m",),      # म
    "\u092f": ("y",),      # य
    "\u0930": ("r",),      # र
    "\u0932": ("l",),      # ल
    "\u0933": ("lx",),     # ळ
    "\u0935": ("w",),      # व
    "\u0936": ("sh",),     # श
    "\u0937": ("sx",),     # ष
    "\u0938": ("s",),      # स
    "\u0939": ("h",),      # ह
    "\u0931": ("rx",),     # ऱ
    # Precomposed nukta forms (accepted if present; decomposed base+NUKTA also handled).
    "\u0958": ("q",),      # क़
    "\u0959": ("x",),      # ख़
    "\u095a": ("gq",),     # ग़
    "\u095b": ("z",),      # ज़
    "\u095c": ("rr",),     # ड़
    "\u095d": ("rrh",),    # ढ़
    "\u095e": ("f",),      # फ़
    "\u095f": ("y",),      # य़
}

# Short aliases used across the module.
HINDI_INDEPENDENT_VOWELS = INDEPENDENT_VOWELS
HINDI_VOWEL_SIGNS = VOWEL_SIGNS
HINDI_CONSONANTS = CONSONANTS

# Devanagari nukta combinations. Mapping matches official Vachik DEV_NUKTA.
NUKTA_MAP: Dict[str, Tuple[str, ...]] = {
    "\u0915": ("q",),      # क़
    "\u0916": ("x",),      # ख़
    "\u0917": ("gq",),     # ग़
    "\u091c": ("z",),      # ज़
    "\u0921": ("rr",),     # ड़
    "\u0922": ("rrh",),    # ढ़
    "\u092b": ("f",),      # फ़
    "\u092f": ("y",),      # य़
}

VIRAMA = "\u094d"      # DEVANAGARI SIGN VIRAMA
ANUSVARA = "\u0902"    # DEVANAGARI SIGN ANUSVARA
VISARGA = "\u0903"     # DEVANAGARI SIGN VISARGA
CANDRABINDU = "\u0901"  # DEVANAGARI SIGN CANDRABINDU
NUKTA = "\u093c"       # DEVANAGARI SIGN NUKTA

ZERO_WIDTH_CHARS = ("\u200c", "\u200d")

# Standard Hindi sentence punctuation is normalized to the official Vachik
# punctuation tokens before validation/G2P.
_HINDI_PUNCTUATION_NORMALIZATION = {
    "\u0964": ".",  # DEVANAGARI DANDA
    "\u0965": ".",  # DEVANAGARI DOUBLE DANDA
}


def _is_hindi_char(ch: str) -> bool:
    return HINDI_START <= ord(ch) <= HINDI_END


def _is_hindi_letter_or_mark(ch: str) -> bool:
    if not _is_hindi_char(ch):
        return False
    return unicodedata.category(ch)[0] in ("L", "M")


class HindiG2PError(ValueError):
    """Raised when Hindi text cannot be converted to the model's phone inventory."""


@dataclass(frozen=True)
class PhoneTable:
    """The official ``tokenizer.json`` phone inventory.

    The Hindi model uses the same ``vachik-phones`` inventory as the Telugu model,
    so the shared :class:`app.telugu_g2p.PhoneTable` loader is reused here.
    """

    phones: Tuple[str, ...]
    phone_to_id: Mapping[str, int]
    spoken_ids: Tuple[int, ...]
    skip_ids: Tuple[int, ...]

    def id_for(self, phone: str) -> int:
        try:
            return self.phone_to_id[phone]
        except KeyError as exc:
            raise HindiG2PError(
                f"Phone {phone!r} is not present in the official Hindi tokenizer."
            ) from exc

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "PhoneTable":
        if data.get("type") != "vachik-phones":
            raise HindiG2PError(
                "Unsupported tokenizer type; expected 'vachik-phones'."
            )
        raw_phones = data.get("phones")
        if not isinstance(raw_phones, list) or not all(
            isinstance(p, str) for p in raw_phones
        ):
            raise HindiG2PError("tokenizer.json has an invalid 'phones' list.")
        phones = tuple(raw_phones)
        if len(phones) != 65:
            raise HindiG2PError(
                f"Expected 65 phones in the official Hindi tokenizer, found {len(phones)}."
            )
        if len(set(phones)) != len(phones):
            raise HindiG2PError("tokenizer.json contains duplicate phone names.")
        phone_to_id = {phone: i for i, phone in enumerate(phones)}
        expected = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "_": 3, ",": 4, ".": 5, "?": 6, "!": 7}
        for phone, expected_id in expected.items():
            actual = phone_to_id.get(phone)
            if actual != expected_id:
                raise HindiG2PError(f"Phone {phone!r} has ID {actual}, expected {expected_id}.")
        spoken_ids = tuple(int(i) for i in data.get("spoken_ids", ()))
        skip_ids = tuple(int(i) for i in data.get("skip_ids", ()))
        if spoken_ids != tuple(range(8, 65)):
            raise HindiG2PError("Unexpected 'spoken_ids' in tokenizer.json.")
        if skip_ids != tuple(range(1, 8)):
            raise HindiG2PError("Unexpected 'skip_ids' in tokenizer.json.")
        missing = EMITTED_HINDI_PHONES - set(phones)
        if missing:
            raise HindiG2PError(
                "The Hindi front end would emit phones absent from tokenizer.json: "
                + ", ".join(sorted(missing))
            )
        return cls(phones=phones, phone_to_id=phone_to_id, spoken_ids=spoken_ids, skip_ids=skip_ids)

    @classmethod
    def from_file(cls, path: str | Path) -> "PhoneTable":
        import json

        path = Path(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise HindiG2PError(f"Could not read the official Hindi tokenizer at {path}.") from exc
        if not isinstance(data, dict):
            raise HindiG2PError("tokenizer.json must contain a JSON object.")
        return cls.from_dict(data)


EMITTED_HINDI_PHONES: frozenset = frozenset(
    {PAD, BOS, EOS, SPACE}
    | set(ALLOWED_PUNCTUATION)
    | {phone for value in INDEPENDENT_VOWELS.values() for phone in value}
    | {phone for value in VOWEL_SIGNS.values() for phone in value}
    | {phone for value in CONSONANTS.values() for phone in value}
    | {phone for value in NUKTA_MAP.values() for phone in value}
)


@lru_cache(maxsize=None)
def _load_hindi_phone_table_cached(path: str) -> PhoneTable:
    return PhoneTable.from_file(path)


def _default_hindi_tokenizer_path() -> Path:
    """Locate the official Hindi tokenizer in the Hugging Face cache."""

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise HindiG2PError(
            "huggingface_hub is required to locate the official Hindi tokenizer."
        ) from exc
    try:
        return Path(
            hf_hub_download(
                repo_id=HINDI_MODEL_ID,
                filename=TOKENIZER_FILENAME,
                local_files_only=True,
            )
        )
    except Exception as exc:
        raise HindiG2PError(
            "Could not locate the official Hindi tokenizer.json. Run the model "
            "download first or set VAANIFLOW_TOKENIZER_JSON."
        ) from exc


def load_hindi_phone_table(path: Optional[str | Path] = None) -> PhoneTable:
    """Load and verify the official Hindi phone inventory."""

    resolved = Path(path).expanduser() if path is not None else _default_hindi_tokenizer_path()
    return _load_hindi_phone_table_cached(str(resolved.resolve()))


def normalize_hindi_text(text: str) -> str:
    """Normalize Hindi text before validation and G2P."""

    if text is None:
        raise HindiG2PError("Please enter some Hindi text to synthesize.")

    for ch in ZERO_WIDTH_CHARS:
        text = text.replace(ch, "")
    for src, dst in _HINDI_PUNCTUATION_NORMALIZATION.items():
        text = text.replace(src, dst)

    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def validate_hindi_text(text: str) -> str:
    """Validate and normalize Hindi (Devanagari) input.

    Returns the normalized text. Raises ``HindiG2PError`` when the input cannot be
    handled by the official Hindi model.
    """

    normalized = normalize_hindi_text(text)
    if not normalized:
        raise HindiG2PError("Please enter some Hindi text to synthesize.")

    has_hindi = False

    for ch in normalized:
        if ch.isspace():
            continue
        category = unicodedata.category(ch)
        if category == "Nd" or ch.isdigit():
            raise HindiG2PError(
                "Numbers are not supported. Please write numbers, dates and "
                "amounts as Hindi words."
            )
        if _is_hindi_letter_or_mark(ch):
            has_hindi = True
            continue
        if ch in ALLOWED_PUNCTUATION:
            continue
        if category.startswith("L"):
            name = unicodedata.name(ch, "")
            if name.startswith("LATIN"):
                raise HindiG2PError(
                    "English/Latin letters are not supported. Please use Hindi script."
                )
            raise HindiG2PError(
                "Only Devanagari script is supported in this version. Please use Hindi characters."
            )
        if category.startswith("P"):
            raise HindiG2PError(f"Unsupported punctuation {ch!r}. Only .,?! are supported.")
        raise HindiG2PError(
            f"Unsupported character {ch!r}. Please use standard Hindi (Devanagari) "
            "script and ordinary punctuation (.,?!)."
        )

    if not has_hindi:
        raise HindiG2PError("Please enter at least one Hindi character.")

    return normalized


HINDI_CONSONANT_PHONES = frozenset(
    phone
    for phones in list(CONSONANTS.values()) + list(NUKTA_MAP.values())
    for phone in phones
)

# Official Viswam anusvara handling: a homorganic nasal before a
# stop/affricate, otherwise the nasal-vowel phone "~".
HOMORGANIC_HINDI: Dict[str, str] = {}
for _nasal, _group in (
    ("ng", "k kh g gh q x gq"),
    ("nj", "c ch j jh z"),
    ("nx", "tx txh dx dxh rr rrh"),
    ("n", "t th d dh"),
    ("m", "p ph b bh f"),
):
    for _consonant in _group.split():
        HOMORGANIC_HINDI[_consonant] = _nasal


def _hindi_nasal_phone(chars: Sequence[str], index: int) -> str:
    for ch in chars[index + 1 :]:
        if ch.isspace() or ch in ALLOWED_PUNCTUATION or ch in _HINDI_PUNCTUATION_NORMALIZATION:
            return "~"
        if ch in (VIRAMA, ANUSVARA, CANDRABINDU, VISARGA, NUKTA):
            continue
        if ch in VOWEL_SIGNS or ch in INDEPENDENT_VOWELS:
            return "~"
        if ch in CONSONANTS:
            return HOMORGANIC_HINDI.get(CONSONANTS[ch][0], "~")
    return "~"


def _schwa_delete(phones: List[str], inherent: List[bool]) -> List[str]:
    """Official Hindi schwa deletion (word-final, then medial VC_CV right-to-left).

    Operates per word: spaces/punctuation/BOS/EOS are hard boundaries so
    deletion never crosses word boundaries (matching official Vachik frontend).
    """

    alive = [True] * len(phones)

    def is_boundary(index: int) -> bool:
        return phones[index] in (BOS, EOS, SPACE) or phones[index] in ALLOWED_PUNCTUATION

    def previous(index: int) -> int:
        index -= 1
        while index >= 0 and not is_boundary(index) and (
            not alive[index] or phones[index] == "~"
        ):
            index -= 1
        if index < 0 or is_boundary(index):
            return -1
        return index

    def following(index: int) -> int:
        index += 1
        while index < len(phones) and not is_boundary(index) and (
            not alive[index] or phones[index] == "~"
        ):
            index += 1
        if index >= len(phones) or is_boundary(index):
            return len(phones)
        return index

    vowel_indices = [i for i, phone in enumerate(phones) if phone in HINDI_VOWEL_PHONES]

    # Group vowel indices by word (boundaries: space/punctuation/BOS/EOS).
    groups: List[List[int]] = []
    current: List[int] = []
    for idx in vowel_indices:
        if current and any(is_boundary(j) for j in range(current[-1] + 1, idx)):
            groups.append(current)
            current = []
        current.append(idx)
    if current:
        groups.append(current)

    for group in groups:
        if len(group) <= 1:
            continue
        last = group[-1]
        c1 = previous(last)
        c0 = previous(c1) if c1 >= 0 else -1
        glide = (
            c1 >= 0
            and c0 >= 0
            and phones[c1] in HINDI_CONSONANT_PHONES
            and phones[c0] in HINDI_CONSONANT_PHONES
            and phones[c1] in ("y", "r", "w")
        )
        if inherent[last] and following(last) >= len(phones) and not glide:
            alive[last] = False

    # Medial schwa: VC_CV pattern, right-to-left within each word.
    for group in groups:
        for i in reversed(group[1:]):
            if not (alive[i] and inherent[i]):
                continue
            c1 = previous(i)
            v1 = previous(c1) if c1 >= 0 else -1
            c2 = following(i)
            v2 = following(c2) if c2 < len(phones) else len(phones)
            if (
                c1 >= 0
                and phones[c1] in HINDI_CONSONANT_PHONES
                and 0 <= v1 < len(phones)
                and phones[v1] in HINDI_VOWEL_PHONES
                and c2 < len(phones)
                and phones[c2] in HINDI_CONSONANT_PHONES
                and 0 <= v2 < len(phones)
                and phones[v2] in HINDI_VOWEL_PHONES
            ):
                alive[i] = False

    return [phone for phone, keep in zip(phones, alive) if keep]


HINDI_VOWEL_PHONES = frozenset(
    phone
    for values in list(VOWEL_SIGNS.values()) + list(INDEPENDENT_VOWELS.values())
    for phone in values
)


def text_to_hindi_phones(text: str) -> List[str]:
    """Convert Hindi (Devanagari) text to the official phone sequence."""

    normalized = validate_hindi_text(text)
    chars = list(normalized)
    phones: List[str] = [BOS]
    inherent: List[bool] = [False]
    index = 0

    def add(phone_values, is_inherent: bool = False) -> None:
        phones.extend(phone_values)
        inherent.extend([is_inherent] * len(phone_values))

    while index < len(chars):
        ch = chars[index]

        if ch.isspace():
            if (
                phones
                and phones[-1] not in (BOS, SPACE)
                and phones[-1] not in ALLOWED_PUNCTUATION
            ):
                add((SPACE,))
            index += 1
            continue

        if ch in ALLOWED_PUNCTUATION:
            if phones and phones[-1] == SPACE:
                phones.pop(); inherent.pop()
            if not phones or phones[-1] != ch:
                add((ch,))
            index += 1
            continue

        if ch in INDEPENDENT_VOWELS:
            add(INDEPENDENT_VOWELS[ch])
            index += 1
            continue

        if ch in CONSONANTS:
            base = CONSONANTS[ch][0]
            index += 1
            nukta_base = base
            nxt = chars[index] if index < len(chars) else None
            if nxt is not None and nxt == NUKTA:
                nukta_base = NUKTA_MAP.get(ch, (base,))[0]
                index += 1
            if nxt is not None and nxt in VOWEL_SIGNS:
                index += 1
                add((nukta_base,))
                add(VOWEL_SIGNS[nxt])
                continue
            if nxt is not None and nxt == VIRAMA:
                index += 1
                add((nukta_base,))
                continue
            # Standalone consonant: the Devanagari inherent vowel is 'a'.
            add((nukta_base,))
            add((INDEPENDENT_VOWELS["\u0905"][0],), is_inherent=True)
            continue

        if ch == CANDRABINDU:
            # Official Vachik keeps candrabindu as a nasal vowel, not homorganic.
            add(("~",))
            index += 1
            continue

        if ch == ANUSVARA:
            add((_hindi_nasal_phone(chars, index),))
            index += 1
            continue

        if ch == VISARGA:
            add(("h",))
            index += 1
            continue

        if ch == VIRAMA:
            raise HindiG2PError(
                "A virama (halant) must follow a consonant and cannot appear alone."
            )

        if ch == NUKTA:
            raise HindiG2PError(
                "A nukta must follow a consonant and cannot appear alone."
            )

        if _is_hindi_letter_or_mark(ch):
            raise HindiG2PError(
                f"Hindi character {ch!r} is not supported by the model's phone set."
            )

        raise HindiG2PError(
            f"Unsupported character {ch!r}. Please use standard Hindi (Devanagari) "
            "script and ordinary punctuation (.,?!)."
        )

    if phones and phones[-1] == SPACE:
        phones.pop(); inherent.pop()

    phones = _schwa_delete(phones, inherent)

    if len(phones) == 1:
        raise HindiG2PError("No speakable Hindi text found.")

    # Match official Vachik: ensure a sentence-final punctuation token.
    if phones[-1] not in ALLOWED_PUNCTUATION:
        phones.append(".")

    phones.append(EOS)
    return phones


def phones_to_hindi_ids(
    phones: Sequence[str],
    table: Optional[PhoneTable] = None,
) -> List[int]:
    """Map a Hindi phone sequence to official token IDs."""

    table = table or load_hindi_phone_table()
    return [table.id_for(phone) for phone in phones]


def text_to_hindi_token_ids(
    text: str,
    table: Optional[PhoneTable] = None,
) -> List[int]:
    """Convert Hindi text to official token IDs."""

    table = table or load_hindi_phone_table()
    return phones_to_hindi_ids(text_to_hindi_phones(text), table)


__all__ = [
    "ALLOWED_PUNCTUATION",
    "EMITTED_HINDI_PHONES",
    "HINDI_END",
    "HINDI_MODEL_ID",
    "HINDI_START",
    "HINDI_CONSONANTS",
    "HINDI_INDEPENDENT_VOWELS",
    "HINDI_VOWEL_SIGNS",
    "PhoneTable",
    "HindiG2PError",
    "load_hindi_phone_table",
    "normalize_hindi_text",
    "phones_to_hindi_ids",
    "text_to_hindi_phones",
    "text_to_hindi_token_ids",
    "validate_hindi_text",
]
