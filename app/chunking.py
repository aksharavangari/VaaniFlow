"""Text chunking helpers for long-form TTS synthesis.

Splits text at natural boundaries so each chunk fits within the model's
utterance frame budget. Character count is not used as a proxy for frame
budget; callers should still retry on frame-budget errors.
"""

from __future__ import annotations

import re
from typing import List

# Sentence-ending punctuation across supported languages.
_SENTENCE_END_RE = re.compile(r"([.!?।॥]+[\s\"')\]]*)")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_for_chunking(text: str) -> str:
    """Normalize whitespace while preserving text content/punctuation."""
    # Keep newlines as sentence boundaries, collapse other whitespace.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r" *\n+ *", "\n", text)
    return text.strip()


def split_sentences(text: str) -> List[str]:
    """Split text into sentence-like chunks, keeping delimiters."""
    text = normalize_for_chunking(text)
    if not text:
        return []

    # Split on newlines first.
    parts: List[str] = []
    for block in text.split("\n"):
        block = block.strip()
        if not block:
            continue
        pieces = _SENTENCE_END_RE.split(block)
        buf = ""
        for piece in pieces:
            if piece == "":
                continue
            if _SENTENCE_END_RE.fullmatch(piece):
                buf += piece
                chunk = buf.strip()
                if chunk:
                    parts.append(chunk)
                buf = ""
            else:
                if buf:
                    # Previous buffer was not a sentence end; keep accumulating.
                    buf += piece
                else:
                    buf = piece
        if buf.strip():
            parts.append(buf.strip())

    return [p for p in parts if p]


def split_long_sentence(text: str, max_chars: int) -> List[str]:
    """Split a long sentence at whitespace boundaries, preserving content."""
    text = normalize_for_chunking(text)
    if len(text) <= max_chars:
        return [text] if text else []

    words = _WHITESPACE_RE.split(text)
    chunks: List[str] = []
    current = ""
    for word in words:
        if not word:
            continue
        candidate = f"{current} {word}".strip() if current else word
        if current and len(candidate) > max_chars:
            chunks.append(current.strip())
            current = word
        else:
            current = candidate

    if current.strip():
        # If a single token is longer than max_chars, hard-split safely.
        if len(current) > max_chars:
            start = 0
            while start < len(current):
                chunks.append(current[start:start + max_chars])
                start += max_chars
        else:
            chunks.append(current.strip())

    return [c for c in chunks if c]


def chunk_text(text: str, *, max_chars: int = 220, max_chunks: int = 12) -> List[str]:
    """Split text into bounded chunks for sequential TTS.

    The strategy prefers sentence boundaries, then word boundaries. It never
    drops content. max_chars is a heuristic pre-split limit; callers must still
    retry on model frame-budget errors.
    """
    text = normalize_for_chunking(text)
    if not text:
        return []

    sentences = split_sentences(text)
    if not sentences:
        sentences = [text]

    # First pass: break oversized sentences.
    pieces: List[str] = []
    for sentence in sentences:
        if len(sentence) <= max_chars:
            pieces.append(sentence)
        else:
            pieces.extend(split_long_sentence(sentence, max_chars))

    # Second pass: pack small adjacent pieces together up to max_chars.
    packed: List[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current} {piece}".strip() if current else piece
        if current and len(candidate) > max_chars:
            packed.append(current.strip())
            current = piece
        else:
            current = candidate
    if current.strip():
        packed.append(current.strip())

    if len(packed) > max_chunks:
        # Merge evenly as a safety valve while preserving order/content.
        merged: List[str] = []
        batch_size = (len(packed) + max_chunks - 1) // max_chunks
        for i in range(0, len(packed), batch_size):
            merged.append(" ".join(packed[i:i + batch_size]).strip())
        packed = [m for m in merged if m]

    return packed or [text]
