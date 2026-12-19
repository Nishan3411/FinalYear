"""Preprocessing utilities and pipeline modules for the SciFact dataset."""

from src.preprocessing.prepare_claims import (
    LABEL_MAPPING,
    build_verification_examples,
    check_cross_split_leakage,
    prepare_claim_split,
)
from src.preprocessing.prepare_corpus import prepare_corpus_records
from src.preprocessing.text_utils import (
    build_searchable_text,
    normalize_scientific_text,
    normalize_sentences,
    write_json,
    write_jsonl,
)

__all__ = [
    "LABEL_MAPPING",
    "build_searchable_text",
    "build_verification_examples",
    "check_cross_split_leakage",
    "normalize_scientific_text",
    "normalize_sentences",
    "prepare_claim_split",
    "prepare_corpus_records",
    "write_json",
    "write_jsonl",
]
