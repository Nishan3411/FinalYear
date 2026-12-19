"""BM25Okapi lexical retriever for the CyberVerify AI cybersecurity evidence corpus."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Callable

from rank_bm25 import BM25Okapi

from src.common.file_io import load_jsonl
from src.cybersecurity.config import CyberPaths
from src.retrieval.tokenizer import tokenize_scientific_text


TokenizerFn = Callable[[str], list[str]]

DEFAULT_TEXT_FIELD = "normalized_text"

# Passage metadata copied into every search result so each hit can be cited.
CITATION_FIELDS: tuple[str, ...] = (
    "doc_id",
    "parent_doc_id",
    "source",
    "category",
    "title",
    "section",
    "source_url",
    "source_version",
    "collected_at",
    "cwe_id",
    "license",
)


def default_corpus_path() -> Path:
    """Return the default processed cybersecurity corpus path."""
    return CyberPaths.from_project_root().processed_dir / "corpus.jsonl"


class BM25Retriever:
    """Reusable BM25Okapi retriever over OWASP / MITRE CWE evidence passages.

    Builds the BM25 index once during initialization and serves repeated
    `search(query, top_k)` calls without rebuilding the index.

    Note:
        BM25 scores measure lexical term-overlap relevance only; they are NOT
        probabilities and do NOT indicate whether a passage supports or refutes
        a cybersecurity claim.
    """

    def __init__(
        self,
        documents: list[dict[str, Any]],
        k1: float = 1.5,
        b: float = 0.75,
        tokenizer: TokenizerFn = tokenize_scientific_text,
        text_field: str = DEFAULT_TEXT_FIELD,
    ) -> None:
        """Initialize and build the BM25 index over evidence passages.

        Args:
            documents: Passage dictionaries containing at least a non-empty
                string `doc_id` (e.g. `owasp::SQL_Injection_Prevention_Cheat_Sheet::p0001`)
                and a non-empty string in `text_field`.
            k1: BM25 term-frequency saturation parameter (must be >= 0).
            b: BM25 document-length normalization parameter (must be in [0, 1]).
            tokenizer: Function converting text into a list of tokens.
            text_field: Passage field to index (default `normalized_text`).

        Raises:
            ValueError: If `documents` is empty, a passage has an invalid or
                duplicate `doc_id` or empty text, or `k1`/`b` are out of range.
        """
        if not documents:
            raise ValueError("Cannot build BM25Retriever with an empty document corpus.")
        if isinstance(k1, bool) or not isinstance(k1, (int, float)) or k1 < 0:
            raise ValueError(f"BM25 parameter 'k1' must be >= 0, got {k1!r}")
        if isinstance(b, bool) or not isinstance(b, (int, float)) or not (0.0 <= b <= 1.0):
            raise ValueError(f"BM25 parameter 'b' must be between 0 and 1, got {b!r}")

        self.k1 = float(k1)
        self.b = float(b)
        self.tokenizer = tokenizer
        self.text_field = text_field

        start_time = time.perf_counter()

        self.documents: list[dict[str, Any]] = []
        self.index_to_doc_id: list[str] = []
        self.doc_id_to_index: dict[str, int] = {}
        self.tokenized_corpus: list[list[str]] = []

        for idx, doc in enumerate(documents):
            doc_id = doc.get("doc_id")
            if not isinstance(doc_id, str) or not doc_id.strip():
                raise ValueError(f"Passage at index {idx} has invalid doc_id: {doc_id!r}")
            if doc_id in self.doc_id_to_index:
                raise ValueError(f"Duplicate doc_id {doc_id!r} found while building BM25 index.")

            text = doc.get(text_field)
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Passage {doc_id!r} has no text in field {text_field!r}.")

            self.documents.append(doc)
            self.index_to_doc_id.append(doc_id)
            self.doc_id_to_index[doc_id] = idx
            self.tokenized_corpus.append(self.tokenizer(text))

        self.bm25 = BM25Okapi(self.tokenized_corpus, k1=self.k1, b=self.b)
        self.index_build_time_seconds = time.perf_counter() - start_time

    @classmethod
    def from_jsonl(
        cls,
        corpus_path: Path | None = None,
        k1: float = 1.5,
        b: float = 0.75,
        tokenizer: TokenizerFn = tokenize_scientific_text,
        text_field: str = DEFAULT_TEXT_FIELD,
    ) -> BM25Retriever:
        """Load a processed JSONL corpus and build a `BM25Retriever`.

        Args:
            corpus_path: Path to the corpus JSONL. Defaults to
                `data/processed/cybersecurity/corpus.jsonl`.
            k1: BM25 `k1` parameter.
            b: BM25 `b` parameter.
            tokenizer: Tokenizer applied identically to corpus and queries.
            text_field: Passage field to index.

        Returns:
            Initialized `BM25Retriever` instance.
        """
        resolved_path = corpus_path if corpus_path is not None else default_corpus_path()
        documents = load_jsonl(resolved_path)
        return cls(documents=documents, k1=k1, b=b, tokenizer=tokenizer, text_field=text_field)

    @property
    def corpus_size(self) -> int:
        """Return the number of indexed passages."""
        return len(self.documents)

    @property
    def vocabulary_size(self) -> int:
        """Return the number of unique tokens in the indexed corpus."""
        return len(self.bm25.idf)

    @property
    def average_doc_length(self) -> float:
        """Return the average tokenized passage length across the corpus."""
        return float(self.bm25.avgdl)

    def get_document_by_id(self, doc_id: str) -> dict[str, Any] | None:
        """Look up a passage dictionary by its `doc_id`."""
        idx = self.doc_id_to_index.get(doc_id)
        return self.documents[idx] if idx is not None else None

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Retrieve the top-K candidate evidence passages for a query string.

        Args:
            query: Natural-language claim or search query.
            top_k: Maximum number of ranked passages to return (positive int).

        Returns:
            Ordered list of result dictionaries containing `rank`, `score`,
            `text`, and the citation fields in `CITATION_FIELDS` (missing
            fields are `None`). Returns `[]` if the query is empty or shares
            no vocabulary with the corpus.

        Raises:
            TypeError: If `query` is not a string.
            ValueError: If `top_k` is not a positive integer.
        """
        if not isinstance(query, str):
            raise TypeError(f"Query must be a str, got {type(query).__name__}")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError(f"'top_k' must be a positive integer, got {top_k!r}")

        query_tokens = self.tokenizer(query)
        if not query_tokens:
            return []

        # Reject queries with zero vocabulary overlap rather than returning
        # arbitrary zero-score passages.
        matching_tokens = [token for token in set(query_tokens) if token in self.bm25.idf]
        if not matching_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)

        # Keep only passages containing at least one query token; break score
        # ties deterministically by ascending doc_id.
        matched_indices = [
            idx
            for idx, doc_freq in enumerate(self.bm25.doc_freqs)
            if any(token in doc_freq for token in matching_tokens)
        ]
        matched_indices.sort(key=lambda idx: (-float(scores[idx]), self.index_to_doc_id[idx]))

        results: list[dict[str, Any]] = []
        for rank, idx in enumerate(matched_indices[:top_k], start=1):
            doc = self.documents[idx]
            result: dict[str, Any] = {"rank": rank, "score": float(scores[idx])}
            result.update({field: doc.get(field) for field in CITATION_FIELDS})
            result["text"] = doc[self.text_field]
            results.append(result)
        return results
