"""Unit tests for technical tokenization and BM25 retrieval over cybersecurity passages."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from src.common.text_utils import write_jsonl
from src.retrieval.bm25_retriever import CITATION_FIELDS, BM25Retriever
from src.retrieval.tokenizer import tokenize_scientific_text


def make_passage(doc_id: str, text: str, **overrides: object) -> dict[str, object]:
    """Build a passage record shaped like `data/processed/cybersecurity/corpus.jsonl`."""
    parent = doc_id.rsplit("::", 1)[0]
    record: dict[str, object] = {
        "doc_id": doc_id,
        "parent_doc_id": parent,
        "source": "owasp_cheatsheet_series",
        "source_version": "git:test",
        "source_url": f"https://example.test/{parent}",
        "title": parent.split("::")[-1].replace("_", " "),
        "category": "Test Category",
        "section": "Test Section",
        "original_text": text,
        "normalized_text": text,
        "searchable_text": text,
        "keywords": [],
        "cwe_id": None,
        "license": "CC-BY-SA-4.0",
        "collected_at": "2026-12-14T00:00:00Z",
    }
    record.update(overrides)
    return record


class TestTechnicalTokenizer(unittest.TestCase):
    """Tests for conservative BM25 tokenization of security text."""

    def test_whitespace_and_case_normalization(self) -> None:
        tokens = tokenize_scientific_text("  Use   HTTPS\tand  HSTS\nON   Login  ")
        self.assertEqual(tokens, ["use", "https", "and", "hsts", "on", "login"])

    def test_preserves_identifiers_versions_and_negation(self) -> None:
        text = "Do NOT use SHA-1 or TLS 1.0; CWE-89 covers SQLi without bcrypt/argon2 on port 8,443."
        tokens = tokenize_scientific_text(text)
        for expected in ("not", "sha-1", "1.0", "cwe-89", "without", "bcrypt/argon2", "8,443"):
            self.assertIn(expected, tokens)

    def test_strips_possessive(self) -> None:
        self.assertEqual(tokenize_scientific_text("OWASP’s guidance"), ["owasp", "guidance"])

    def test_empty_and_whitespace_queries_return_empty_list(self) -> None:
        self.assertEqual(tokenize_scientific_text(""), [])
        self.assertEqual(tokenize_scientific_text("   \t\n  "), [])


class TestBM25Retriever(unittest.TestCase):
    """Tests for BM25 index construction, ranking, citations, and edge cases."""

    def setUp(self) -> None:
        self.corpus = [
            make_passage(
                "owasp::Password_Storage_Cheat_Sheet::p0003",
                "Use a slow adaptive password hashing algorithm such as Argon2id or bcrypt with a salt.",
                category="Password Storage",
            ),
            make_passage(
                "owasp::SQL_Injection_Prevention_Cheat_Sheet::p0001",
                "Parameterized queries prevent SQL injection by separating code from data.",
                category="SQL Injection",
            ),
            make_passage(
                "cwe::CWE-916::p0000",
                "Use of password hash with insufficient computational effort enables brute force attacks.",
                source="mitre_cwe",
                cwe_id="CWE-916",
            ),
        ]
        self.retriever = BM25Retriever(self.corpus)

    def test_index_construction_and_string_doc_id_mapping(self) -> None:
        self.assertEqual(self.retriever.corpus_size, 3)
        self.assertGreater(self.retriever.vocabulary_size, 0)
        self.assertEqual(
            self.retriever.index_to_doc_id,
            [
                "owasp::Password_Storage_Cheat_Sheet::p0003",
                "owasp::SQL_Injection_Prevention_Cheat_Sheet::p0001",
                "cwe::CWE-916::p0000",
            ],
        )
        self.assertEqual(self.retriever.doc_id_to_index["cwe::CWE-916::p0000"], 2)
        doc = self.retriever.get_document_by_id("owasp::SQL_Injection_Prevention_Cheat_Sheet::p0001")
        self.assertEqual(doc["category"], "SQL Injection")

    def test_ranking_and_citation_fields(self) -> None:
        results = self.retriever.search("Parameterized queries stop SQL injection", top_k=2)
        self.assertEqual(results[0]["rank"], 1)
        self.assertEqual(results[0]["doc_id"], "owasp::SQL_Injection_Prevention_Cheat_Sheet::p0001")
        for field in (*CITATION_FIELDS, "text", "score", "rank"):
            self.assertIn(field, results[0])
        self.assertEqual(results[0]["source_url"], "https://example.test/owasp::SQL_Injection_Prevention_Cheat_Sheet")
        self.assertEqual(results[0]["text"], self.corpus[1]["normalized_text"])

    def test_indexes_normalized_text_field(self) -> None:
        docs = [
            make_passage("x::A::p0000", "argon2id hashing", searchable_text="unrelated words"),
            make_passage("x::B::p0000", "session cookies", searchable_text="argon2id"),
        ]
        results = BM25Retriever(docs).search("argon2id", top_k=5)
        self.assertEqual([r["doc_id"] for r in results], ["x::A::p0000"])

    def test_empty_and_unmatched_queries_return_no_results(self) -> None:
        self.assertEqual(self.retriever.search("", top_k=5), [])
        self.assertEqual(self.retriever.search("   \n\t ", top_k=5), [])
        self.assertEqual(self.retriever.search("quantum entanglement photonics", top_k=5), [])

    def test_invalid_top_k_raises_value_error(self) -> None:
        for invalid in (0, -3, True, "5"):
            with self.assertRaises(ValueError):
                self.retriever.search("password", top_k=invalid)  # type: ignore[arg-type]

    def test_invalid_doc_ids_and_empty_text_rejected(self) -> None:
        for bad_id in (123, "", "   ", None):
            passage = make_passage("a::b::p0", "text")
            passage["doc_id"] = bad_id
            with self.assertRaises(ValueError):
                BM25Retriever([passage])
        with self.assertRaises(ValueError):
            BM25Retriever([make_passage("a::b::p0", "x"), make_passage("a::b::p0", "y")])
        with self.assertRaises(ValueError):
            BM25Retriever([make_passage("a::b::p0", "   ")])

    def test_deterministic_tie_breaking_by_doc_id(self) -> None:
        tied_docs = [
            make_passage("owasp::Zeta::p0000", "CSRF tokens protect state changing requests."),
            make_passage("owasp::Alpha::p0000", "CSRF tokens protect state changing requests."),
            make_passage("owasp::Other::p0000", "Logging should exclude secrets."),
        ]
        results = BM25Retriever(tied_docs).search("csrf tokens", top_k=5)
        self.assertEqual([r["doc_id"] for r in results], ["owasp::Alpha::p0000", "owasp::Zeta::p0000"])
        self.assertAlmostEqual(results[0]["score"], results[1]["score"])

    def test_from_jsonl_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "corpus.jsonl"
            write_jsonl(self.corpus, path)
            retriever = BM25Retriever.from_jsonl(path)
            self.assertEqual(retriever.corpus_size, 3)
            top = retriever.search("bcrypt salt", top_k=1)[0]
            self.assertEqual(top["doc_id"], "owasp::Password_Storage_Cheat_Sheet::p0003")


if __name__ == "__main__":
    unittest.main()
