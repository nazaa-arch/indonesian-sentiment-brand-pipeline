"""Indonesian informal text and live-commerce slang normalization utilities."""

from __future__ import annotations

import re

from .lexicon import DOUBLE_LETTER_WHITELIST, MULTIWORD_SLANG, SLANG_MAP

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_HANDLE_RE = re.compile(r"@[A-Za-z0-9_]+")
_ELONGATED_RE = re.compile(r"([a-zA-Z])\1{2,}")
_WORD_RE = re.compile(r"[a-zA-Z]+")
_MULTISPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+|[!?.,;:/-]+", re.IGNORECASE)

# Pre-compile single-pass multi-word slang regex (longest match first)
_SORTED_MULTIWORD = sorted(MULTIWORD_SLANG.keys(), key=len, reverse=True)
_MULTIWORD_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(p) for p in _SORTED_MULTIWORD) + r")\b"
)


def collapse_elongations(text: str) -> str:
    """Collapse repeated characters such as 'baguuusss' -> 'bagus' and 'gacoooor' -> 'gacor'.

    Preserves valid Indonesian double-letter words (e.g. 'maaaaf' -> 'maaf', 'saaattt' -> 'saat').
    """

    def _fix_word(match: re.Match[str]) -> str:
        word = match.group(0)
        lower = word.lower()
        if lower in DOUBLE_LETTER_WHITELIST:
            return word
        # Check if collapsing runs of >=3 to 2 matches a valid double-letter Indonesian word
        collapsed_two = _ELONGATED_RE.sub(r"\1\1", lower)
        if collapsed_two in DOUBLE_LETTER_WHITELIST:
            return collapsed_two
        # Collapse runs of >=3 to 1, and also check if a trailing run of 2 collapsed gives whitelist
        collapsed_one = _ELONGATED_RE.sub(r"\1", lower)
        for cand in (collapsed_one, re.sub(r"([a-z])\1+", r"\1\1", lower)):
            if cand in DOUBLE_LETTER_WHITELIST:
                return cand
        # Handle mixed runs like 'saaattt' -> 'saat'
        mixed = re.sub(r"([a-z])\1{2,}", r"\1\1", lower, count=1)
        mixed = _ELONGATED_RE.sub(r"\1", mixed)
        if mixed in DOUBLE_LETTER_WHITELIST:
            return mixed
        return collapsed_one

    return _WORD_RE.sub(_fix_word, text)


def normalize_indonesian_text(text: str, *, mask_entities: bool = False) -> str:
    """Normalize Indonesian customer review & live-commerce text for sentiment analysis.

    Steps:
    1. Strip URLs and optionally mask @mentions.
    2. Lowercase and apply whitelist-aware elongation collapse.
    3. Normalize multi-word slang phrases in a single compiled regex pass.
    4. Token-level slang/abbreviation expansion (preserving negations & punctuation).
    """
    if not text or not text.strip():
        return ""

    cleaned = _URL_RE.sub(" ", text)
    if mask_entities:
        cleaned = _HANDLE_RE.sub(" <user> ", cleaned)

    cleaned = cleaned.lower()
    cleaned = collapse_elongations(cleaned)
    cleaned = _MULTIWORD_RE.sub(lambda m: MULTIWORD_SLANG[m.group(0)], cleaned)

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
