"""Lightweight scientific text tokenizer for BM25 lexical retrieval.

This tokenizer is intentionally conservative:
- It applies identical normalization and tokenization to documents and queries.
- It preserves scientific terms, numbers, units, negation words (such as
  'not', 'no', 'without'), hyphenated biomedical terms, and Unicode symbols
  such as Greek letters.
- It avoids aggressive stemming or stop-word removal so negation and domain
  terminology remain intact.
"""

from __future__ import annotations

import re
import unicodedata

from src.preprocessing.text_utils import normalize_scientific_text


# Strip possessive endings ('s / ’s) so terms like "CD33's" match "CD33".
_POSSESSIVE_PATTERN = re.compile(r"['’]s\b")

# Match alphanumeric/Unicode word tokens while preserving internal hyphens,
# decimal points, slashes (for units like mg/kg), thousands commas in numbers,
# and optional trailing percentage signs (e.g., 10-20%).
_SCIENTIFIC_TOKEN_PATTERN = re.compile(
    r"[^\W_]+(?:(?:[-./]|,(?=\d))[^\W_]+)*%?",
    flags=re.UNICODE,
)


def tokenize_scientific_text(text: str) -> list[str]:
    """Tokenize scientific text conservatively for BM25 indexing and search.

    Args:
        text: Input document text or claim query.

    Returns:
        List of normalized lowercase tokens. Returns an empty list for empty
        or whitespace-only inputs.

    Raises:
        TypeError: If `text` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected str for tokenization, got {type(text).__name__}")

    # Normalize Unicode compatibility forms (e.g., micro sign -> Greek mu,
    # non-breaking spaces -> regular spaces) without modifying the caller's string.
    unicode_normalized = unicodedata.normalize("NFKC", text)
    whitespace_normalized = normalize_scientific_text(unicode_normalized)
    if not whitespace_normalized:
        return []

    lowercased = whitespace_normalized.lower()
    without_possessives = _POSSESSIVE_PATTERN.sub("", lowercased)
    return _SCIENTIFIC_TOKEN_PATTERN.findall(without_possessives)
