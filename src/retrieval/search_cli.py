"""Command-line search interface for BM25 lexical candidate evidence retrieval."""

from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Sequence

from src.retrieval.bm25_retriever import BM25Retriever


def format_text_preview(text: str, max_chars: int = 320) -> str:
    """Create a concise, single-line preview of a passage."""
    full_text = " ".join(text.split())
    if len(full_text) <= max_chars:
        return full_text
    return full_text[: max_chars - 3].rstrip() + "..."


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for BM25 candidate evidence search."""
    parser = argparse.ArgumentParser(
        description="Search the OWASP / MITRE CWE cybersecurity corpus using BM25 lexical retrieval."
    )
    parser.add_argument(
        "--query",
        type=str,
        required=True,
        help="Cybersecurity claim or search query text.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of top candidate passages to display (default: 5).",
    )
    parser.add_argument(
        "--corpus-path",
        type=Path,
        default=None,
        help="Optional path to processed corpus.jsonl (defaults to data/processed/cybersecurity/corpus.jsonl).",
    )
    parser.add_argument(
        "--k1",
        type=float,
        default=1.5,
        help="BM25 k1 parameter (default: 1.5).",
    )
    parser.add_argument(
        "--b",
        type=float,
        default=0.75,
        help="BM25 b parameter (default: 0.75).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Execute a BM25 search query from the command line and display results."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    retriever = BM25Retriever.from_jsonl(
        corpus_path=args.corpus_path,
        k1=args.k1,
        b=args.b,
    )

    start_time = time.perf_counter()
    results = retriever.search(args.query, top_k=args.top_k)
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    print("\n" + "=" * 72)
    print("BM25 CANDIDATE EVIDENCE SEARCH")
    print("=" * 72)
    print(f"Original query        : {args.query}")
    print(f"Search execution time : {elapsed_ms:.3f} ms")
    print(f"Requested top-k       : {args.top_k}")
    print(f"Returned candidates   : {len(results)}")
    print(
        "\nIMPORTANT: Retrieved passages are lexical BM25 candidate evidence only, "
        "NOT verified supporting or contradicting evidence. BM25 scores reflect keyword "
        "overlap, not probability or claim verification confidence."
    )

    if not results:
        print("\nNo matching passages found (empty query or no shared corpus vocabulary).")
        return

    print("\nRanked Candidate Passages:")
    for item in results:
        print("-" * 72)
        print(f"Rank {item['rank']} | BM25 score={item['score']:.4f}")
        print(f"ID       : {item['doc_id']}")
        print(f"Source   : {item['source']} ({item['source_version']}) | Category: {item['category']}")
        print(f"Heading  : {item['title']} > {item['section']}")
        print(f"URL      : {item['source_url']}")
        print(f"Collected: {item['collected_at']}")
        print(f"Preview  : {format_text_preview(item['text'])}")


if __name__ == "__main__":
    main()
