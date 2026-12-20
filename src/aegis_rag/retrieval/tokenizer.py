"""Bilingual (English + CJK) tokenizer and feature extractor for sparse/dense retrieval."""

from __future__ import annotations

import re

_ASCII_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._/-][a-z0-9]+)*")
_CJK_SPAN_RE = re.compile(r"[\u4e00-\u9fff]+")

STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
        "的",
        "了",
        "和",
        "是",
        "在",
        "有",
        "吗",
        "呢",
        "什么",
        "如何",
        "怎么",
        "请问",
    }
)


def _light_stem(token: str) -> str:
    """Apply lightweight suffix stripping for English morphological variants."""
    if len(token) <= 4 or not token.isalpha():
        return token
    for suffix in ("ation", "ment", "ness", "ing", "ies", "ied", "ers", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            if suffix == "ies":
                return token[:-3] + "y"
            return token[: -len(suffix)]
    return token


def tokenize(text: str, *, remove_stopwords: bool = True, stem: bool = True) -> list[str]:
    """Tokenize mixed English and Chinese text into normalized search terms."""
    lowered = text.lower()
    tokens: list[str] = []

    for match in _ASCII_TOKEN_RE.finditer(lowered):
        raw = match.group(0)
        if remove_stopwords and raw in STOPWORDS:
            continue
        tokens.append(_light_stem(raw) if stem else raw)
        # Also emit sub-parts for hyphenated/slashed terms like "cross-encoder" or "rpo/rto".
        if any(sep in raw for sep in ("-", "/", "_")):
            for part in re.split(r"[-/_]", raw):
                if part and (not remove_stopwords or part not in STOPWORDS):
                    tokens.append(_light_stem(part) if stem else part)

    for match in _CJK_SPAN_RE.finditer(lowered):
        span = match.group(0)
        if len(span) == 1:
            if not remove_stopwords or span not in STOPWORDS:
                tokens.append(span)
            continue
        # Emit both unigrams and bigrams for robust Chinese lexical recall.
        for ch in span:
            if not remove_stopwords or ch not in STOPWORDS:
                tokens.append(ch)
        for i in range(len(span) - 1):
            bg = span[i : i + 2]
            if not remove_stopwords or bg not in STOPWORDS:
                tokens.append(bg)

    return tokens


def char_ngrams(text: str, n_values: tuple[int, ...] = (3, 4)) -> list[str]:
    """Extract subword character n-grams for dense hashed representations."""
    compact = re.sub(r"\s+", " ", text.lower()).strip()
    grams: list[str] = []
    for n in n_values:
        if len(compact) < n:
            continue
        for i in range(len(compact) - n + 1):
            gram = compact[i : i + n]
            if gram.strip():
                grams.append(f"g{n}:{gram}")
    return grams
