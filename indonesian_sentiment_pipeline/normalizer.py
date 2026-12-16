"""Indonesian informal text and slang normalization utilities."""

from __future__ import annotations

import re

from .lexicon import MULTIWORD_SLANG, SLANG_MAP

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_HANDLE_RE = re.compile(r"@[A-Za-z0-9_]+")
_ELONGATED_RE = re.compile(r"(.)\1{2,}")
_MULTISPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+|[!?.,;:/-]+", re.IGNORECASE)


def collapse_elongations(text: str) -> str:
    """Collapse repeated characters such as 'baguuusss' -> 'bagus'."""
    return _ELONGATED_RE.sub(r"\1", text)


def normalize_indonesian_text(text: str, *, mask_entities: bool = False) -> str:
    """Normalize Indonesian customer review text for downstream sentiment analysis.

    Steps:
    1. Strip URLs and optionally mask @mentions.
    2. Lowercase and collapse elongated character repetitions.
    3. Normalize multi-word slang phrases (e.g. 'fast respon' -> 'respon cepat').
    4. Token-level slang/abbreviation expansion (e.g. 'gak' -> 'tidak', 'bgt' -> 'banget').
    """
    if not text or not text.strip():
        return ""

    cleaned = _URL_RE.sub(" ", text)
    if mask_entities:
        cleaned = _HANDLE_RE.sub(" <user> ", cleaned)

    cleaned = cleaned.lower()
    cleaned = collapse_elongations(cleaned)

    # Normalize multi-word expressions before splitting tokens.
    for phrase, replacement in MULTIWORD_SLANG.items():
        pattern = re.compile(rf"\b{re.escape(phrase)}\b")
        cleaned = pattern.sub(replacement, cleaned)

    tokens = _TOKEN_RE.findall(cleaned)
    normalized_tokens: list[str] = []
    for token in tokens:
        if token.isalpha() or token.isalnum():
            mapped = SLANG_MAP.get(token, token)
            normalized_tokens.extend(mapped.split())
        else:
            normalized_tokens.append(token)

    result = " ".join(normalized_tokens)
    result = re.sub(r"\s+([!?.,;:])", r"\1", result)
    return _MULTISPACE_RE.sub(" ", result).strip()


def tokenize_words(normalized_text: str) -> list[str]:
    """Extract lowercase word tokens from already-normalized text."""
    return re.findall(r"[a-z0-9]+", normalized_text.lower())
