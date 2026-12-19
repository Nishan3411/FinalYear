"""Conservative scientific text normalization and JSON/JSONL file I/O helpers.

These utilities preserve scientific terminology, capitalization, numbers,
units, punctuation, negation, mathematical expressions, and sentence
boundaries so downstream transformer models receive faithful inputs.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Iterable


_WHITESPACE_PATTERN = re.compile(r"\s+")


def normalize_scientific_text(text: str) -> str:
    """Apply conservative whitespace normalization to scientific text.

    Strips leading/trailing whitespace and collapses repeated internal
    whitespace (spaces, tabs, newlines) into a single ASCII space while
    preserving capitalization, numbers, units, punctuation, negation, and
    mathematical expressions.

    Args:
        text: Raw input string.

    Returns:
        Conservatively normalized string.

    Raises:
        TypeError: If `text` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected str for text normalization, got {type(text).__name__}")
    return _WHITESPACE_PATTERN.sub(" ", text).strip()


def normalize_sentences(sentences: list[str]) -> list[str]:
    """Normalize each sentence individually while preserving sentence boundaries.

    Args:
        sentences: Ordered list of raw abstract sentences.

    Returns:
        List of normalized sentences with a 1-to-1 index correspondence to
        the input list.

    Raises:
        TypeError: If `sentences` is not a list of strings.
    """
    if not isinstance(sentences, list):
        raise TypeError(f"Expected list of sentences, got {type(sentences).__name__}")
    return [normalize_scientific_text(sentence) for sentence in sentences]


def build_searchable_text(title: str, normalized_sentences: list[str]) -> str:
    """Combine a normalized document title and abstract sentences for indexing.

    Args:
        title: Normalized document title.
        normalized_sentences: Conservatively normalized abstract sentences.

    Returns:
        Single combined string containing the title followed by the abstract
        sentences joined by single spaces.
    """
    normalized_title = normalize_scientific_text(title)
    parts = [part for part in (normalized_title, *normalized_sentences) if part]
    return " ".join(parts)


def write_jsonl(records: Iterable[dict[str, Any]], output_path: Path) -> int:
    """Write an iterable of dictionary records to a UTF-8 JSONL file.

    Creates parent directories automatically if they do not exist.

    Args:
        records: Iterable of JSON-serializable dictionaries.
        output_path: Destination `.jsonl` file path.

    Returns:
        Number of records written.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def write_json(payload: dict[str, Any], output_path: Path) -> None:
    """Write a dictionary payload to a formatted, deterministic UTF-8 JSON file.

    Args:
        payload: JSON-serializable dictionary.
        output_path: Destination `.json` file path.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
