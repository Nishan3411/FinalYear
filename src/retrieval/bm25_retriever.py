"""BM25Okapi lexical retriever for the processed SciFact corpus."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Callable

from rank_bm25 import BM25Okapi

from src.explore_dataset import get_project_root, load_jsonl
from src.preprocessing.text_utils import build_searchable_text, normalize_sentences
from src.retrieval.tokenizer import tokenize_scientific_text


TokenizerFn = Callable[[str], list[str]]


class BM25Retriever:
    """Reusable BM25Okapi retriever over scientific research abstracts.

    Builds the inverted/BM25 index once during initialization and serves
    repeated `search(query, top_k)` calls without rebuilding the index.

    Note:
        BM25 scores measure lexical term-overlap relevance only; they are NOT
        probabilities and do NOT indicate whether evidence supports or refutes
        a scientific claim.
    """

    def __init__(
        self,
        documents: list[dict[str, Any]],
        k1: float = 1.5,
        b: float = 0.75,
        tokenizer: TokenizerFn = tokenize_scientific_text,
    ) -> None:
        """Initialize and build the BM25 index over processed corpus documents.

        Args:
            documents: List of corpus document dictionaries containing at least
                `doc_id`, `title`, and `abstract` (and ideally `searchable_text`).
            k1: BM25 term-frequency saturation parameter (must be >= 0).
            b: BM25 document-length normalization parameter (must be in [0, 1]).
            tokenizer: Function converting text into a list of tokens.

        Raises:
            ValueError: If `documents` is empty, contains duplicate `doc_id`s,
                or `k1`/`b` are outside valid ranges.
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

        start_time = time.perf_counter()

        self.documents: list[dict[str, Any]] = []
        self.index_to_doc_id: list[int] = []
        self.doc_id_to_index: dict[int, int] = {}
        self.tokenized_corpus: list[list[str]] = []

        for idx, doc in enumerate(documents):
            doc_id = doc.get("doc_id")
            if not isinstance(doc_id, int) or isinstance(doc_id, bool):
                raise ValueError(f"Document at index {idx} has invalid doc_id: {doc_id!r}")
            if doc_id in self.doc_id_to_index:
                raise ValueError(f"Duplicate doc_id {doc_id} found while building BM25 index.")

            searchable_text = self._extract_searchable_text(doc)
            tokens = self.tokenizer(searchable_text)

            self.documents.append(doc)
            self.index_to_doc_id.append(doc_id)
            self.doc_id_to_index[doc_id] = idx
            self.tokenized_corpus.append(tokens)

        self.bm25 = BM25Okapi(self.tokenized_corpus, k1=self.k1, b=self.b)
        self.index_build_time_seconds = time.perf_counter() - start_time

    @staticmethod
    def _extract_searchable_text(doc: dict[str, Any]) -> str:
        """Obtain normalized title + abstract text for BM25 indexing."""
        searchable = doc.get("searchable_text")
        if isinstance(searchable, str) and searchable.strip():
            return searchable

        title = doc.get("title_normalized") or doc.get("title") or ""
        abstract = doc.get("abstract_normalized") or doc.get("abstract") or []
        return build_searchable_text(str(title), normalize_sentences(list(abstract)))

    @classmethod
    def from_jsonl(
        cls,
        corpus_path: Path | None = None,
        k1: float = 1.5,
        b: float = 0.75,
        tokenizer: TokenizerFn = tokenize_scientific_text,
    ) -> BM25Retriever:
        """Load a processed JSONL corpus file and build a `BM25Retriever`.

        Args:
            corpus_path: Path to `data/processed/corpus.jsonl`. Defaults to the
                project's processed corpus path.
            k1: BM25 `k1` parameter.
            b: BM25 `b` parameter.
            tokenizer: Tokenizer applied identically to corpus and queries.

        Returns:
            Initialized `BM25Retriever` instance.
        """
        resolved_path = (
            corpus_path
            if corpus_path is not None
            else get_project_root() / "data" / "processed" / "corpus.jsonl"
        )
        documents = load_jsonl(resolved_path)
        return cls(documents=documents, k1=k1, b=b, tokenizer=tokenizer)

    @property
    def corpus_size(self) -> int:
        """Return the number of indexed documents."""
        return len(self.documents)

    @property
    def vocabulary_size(self) -> int:
        """Return the number of unique tokens in the indexed corpus."""
        return len(self.bm25.idf)

    @property
    def average_doc_length(self) -> float:
        """Return the average tokenized document length across the corpus."""
        return float(self.bm25.avgdl)

    def get_document_by_id(self, doc_id: int) -> dict[str, Any] | None:
        """Look up a corpus document dictionary by its `doc_id`."""
        idx = self.doc_id_to_index.get(doc_id)
        return self.documents[idx] if idx is not None else None

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Retrieve the top-K candidate documents for a query string.

        Args:
            query: Natural-language claim or search query.
            top_k: Maximum number of ranked documents to return (positive int).

        Returns:
            Ordered list of candidate evidence dictionaries containing `rank`,
            `doc_id`, `title`, `abstract`, and `score`. Returns `[]` if the
            query is empty or shares no vocabulary with the corpus.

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

        # Explicitly reject queries that have zero vocabulary overlap with the corpus
        # rather than returning arbitrary zero-score documents.
        query_token_set = set(query_tokens)
        matching_tokens = [token for token in query_token_set if token in self.bm25.idf]
        if not matching_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)

        # Keep only documents that actually contain at least one query token,
        # and break score ties deterministically by ascending doc_id.
        matched_indices = [
            idx
            for idx, doc_freq in enumerate(self.bm25.doc_freqs)
            if any(token in doc_freq for token in matching_tokens)
        ]
        if not matched_indices:
            return []

        matched_indices.sort(
            key=lambda idx: (-float(scores[idx]), self.index_to_doc_id[idx])
        )

        results: list[dict[str, Any]] = []
        for rank, idx in enumerate(matched_indices[:top_k], start=1):
            doc = self.documents[idx]
            results.append(
                {
                    "rank": rank,
                    "doc_id": doc["doc_id"],
                    "title": doc["title"],
                    "abstract": list(doc["abstract"]),
                    "score": float(scores[idx]),
                }
            )
        return results
