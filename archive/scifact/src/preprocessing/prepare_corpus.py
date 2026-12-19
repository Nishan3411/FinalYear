"""Corpus preprocessing module for the SciFact scientific abstracts dataset."""

from __future__ import annotations

from typing import Any

from src.preprocessing.text_utils import (
    build_searchable_text,
    normalize_scientific_text,
    normalize_sentences,
)


def prepare_corpus_records(
    raw_corpus: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]], dict[str, Any]]:
    """Validate and preprocess raw SciFact corpus records.

    Preserves original `doc_id`, `title`, `abstract` sentence boundaries, and
    `structured` flags while adding conservatively normalized text fields and
    a combined `searchable_text` field.

    Malformed or duplicate records are never silently dropped; every skipped
    record and its reason are captured in the returned statistics dictionary.

    Args:
        raw_corpus: Raw dictionary records loaded from `corpus.jsonl`.

    Returns:
        Tuple of:
            - `processed_records`: List of preprocessed corpus dictionaries.
            - `corpus_by_id`: Mapping from `doc_id` to preprocessed corpus record.
            - `stats`: Corpus preprocessing and validation statistics.
    """
    processed_records: list[dict[str, Any]] = []
    corpus_by_id: dict[int, dict[str, Any]] = {}
    skipped_records: list[dict[str, Any]] = []
    duplicate_doc_ids: list[int] = []

    for index, record in enumerate(raw_corpus):
        if not isinstance(record, dict):
            skipped_records.append(
                {"index": index, "doc_id": None, "reason": "record is not a dictionary"}
            )
            continue

        doc_id = record.get("doc_id")
        title = record.get("title")
        abstract = record.get("abstract")
        structured = record.get("structured")

        if not isinstance(doc_id, int) or isinstance(doc_id, bool):
            skipped_records.append(
                {"index": index, "doc_id": doc_id, "reason": "invalid or missing integer doc_id"}
            )
            continue

        if doc_id in corpus_by_id:
            duplicate_doc_ids.append(doc_id)
            skipped_records.append(
                {"index": index, "doc_id": doc_id, "reason": "duplicate doc_id in corpus"}
            )
            continue

        if not isinstance(title, str) or not title.strip():
            skipped_records.append(
                {"index": index, "doc_id": doc_id, "reason": "missing or empty title"}
            )
            continue

        if (
            not isinstance(abstract, list)
            or len(abstract) == 0
            or not all(isinstance(sentence, str) and sentence.strip() for sentence in abstract)
        ):
            skipped_records.append(
                {
                    "index": index,
                    "doc_id": doc_id,
                    "reason": "missing, empty, or non-string abstract sentences",
                }
            )
            continue

        if not isinstance(structured, bool):
            skipped_records.append(
                {
                    "index": index,
                    "doc_id": doc_id,
                    "reason": "missing or non-boolean 'structured' flag",
                }
            )
            continue

        normalized_title = normalize_scientific_text(title)
        normalized_abstract = normalize_sentences(abstract)
        searchable_text = build_searchable_text(normalized_title, normalized_abstract)

        processed_record: dict[str, Any] = {
            "doc_id": doc_id,
            "title": title,
            "title_normalized": normalized_title,
            "abstract": list(abstract),
            "abstract_normalized": normalized_abstract,
            "searchable_text": searchable_text,
            "sentence_count": len(abstract),
            "structured": structured,
        }

        processed_records.append(processed_record)
        corpus_by_id[doc_id] = processed_record

    stats: dict[str, Any] = {
        "original_count": len(raw_corpus),
        "processed_count": len(processed_records),
        "duplicate_doc_id_count": len(duplicate_doc_ids),
        "duplicate_doc_ids": duplicate_doc_ids,
        "skipped_count": len(skipped_records),
        "skipped_records": skipped_records,
    }
    return processed_records, corpus_by_id, stats
