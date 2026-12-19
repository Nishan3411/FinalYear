"""Unit tests for scientific tokenization, BM25 retrieval, and evaluation rules."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.preprocessing.text_utils import write_jsonl
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.evaluate_bm25 import evaluate_bm25_on_dev
from src.retrieval.tokenizer import tokenize_scientific_text


class TestScientificTokenizer(unittest.TestCase):
    """Tests for conservative BM25 scientific tokenization."""

    def test_whitespace_and_case_normalization(self) -> None:
        text = "  CD33   and  TGF-β\texpression\nIN   Mice  "
        tokens = tokenize_scientific_text(text)
        self.assertEqual(tokens, ["cd33", "and", "tgf-β", "expression", "in", "mice"])

    def test_preserves_numbers_units_hyphenated_terms_and_negation(self) -> None:
        text = "0-dimensional biomaterials do NOT induce 1.5 mg/kg without 10-20% loss in 1,000 cells."
        tokens = tokenize_scientific_text(text)
        for expected in ("0-dimensional", "not", "1.5", "mg/kg", "without", "10-20%", "1,000"):
            self.assertIn(expected, tokens)

    def test_preserves_unicode_and_strips_possessive(self) -> None:
        tokens = tokenize_scientific_text("CD33’s motif binds 5 µm TGF-β.")
        self.assertEqual(tokens, ["cd33", "motif", "binds", "5", "μm", "tgf-β"])

    def test_empty_and_whitespace_queries_return_empty_list(self) -> None:
        self.assertEqual(tokenize_scientific_text(""), [])
        self.assertEqual(tokenize_scientific_text("   \t\n  "), [])


class TestBM25Retriever(unittest.TestCase):
    """Tests for BM25 index construction, ranking, tie-breaking, and edge cases."""

    def setUp(self) -> None:
        self.corpus = [
            {
                "doc_id": 300,
                "title": "Vitamin D supplementation and bone density",
                "title_normalized": "Vitamin D supplementation and bone density",
                "abstract": ["Vitamin D reduces the risk of osteoporosis in elderly adults."],
                "abstract_normalized": ["Vitamin D reduces the risk of osteoporosis in elderly adults."],
                "searchable_text": "Vitamin D supplementation and bone density Vitamin D reduces the risk of osteoporosis in elderly adults.",
            },
            {
                "doc_id": 100,
                "title": "Prion protein prevalence survey",
                "title_normalized": "Prion protein prevalence survey",
                "abstract": ["Abnormal PrP positivity was observed in appendix samples."],
                "abstract_normalized": ["Abnormal PrP positivity was observed in appendix samples."],
                "searchable_text": "Prion protein prevalence survey Abnormal PrP positivity was observed in appendix samples.",
            },
            {
                "doc_id": 200,
                "title": "Calcium intake and skeletal health",
                "title_normalized": "Calcium intake and skeletal health",
                "abstract": ["Calcium combined with Vitamin D supports mineral density."],
                "abstract_normalized": ["Calcium combined with Vitamin D supports mineral density."],
                "searchable_text": "Calcium intake and skeletal health Calcium combined with Vitamin D supports mineral density.",
            },
        ]
        self.retriever = BM25Retriever(self.corpus)

    def test_index_construction_and_doc_id_mapping(self) -> None:
        self.assertEqual(self.retriever.corpus_size, 3)
        self.assertGreater(self.retriever.vocabulary_size, 0)
        self.assertEqual(self.retriever.index_to_doc_id, [300, 100, 200])
        self.assertEqual(self.retriever.doc_id_to_index, {300: 0, 100: 1, 200: 2})
        self.assertEqual(self.retriever.get_document_by_id(100)["doc_id"], 100)

    def test_ranking_on_synthetic_corpus(self) -> None:
        results = self.retriever.search("Vitamin D reduces osteoporosis", top_k=2)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["rank"], 1)
        self.assertEqual(results[0]["doc_id"], 300)
        self.assertGreaterEqual(results[0]["score"], results[1]["score"])
        self.assertIn("abstract", results[0])
        self.assertIn("title", results[0])

    def test_empty_and_unmatched_queries_return_no_results(self) -> None:
        self.assertEqual(self.retriever.search("", top_k=5), [])
        self.assertEqual(self.retriever.search("   \n\t ", top_k=5), [])
        self.assertEqual(self.retriever.search("quantum entanglement photonics", top_k=5), [])

    def test_invalid_top_k_raises_value_error(self) -> None:
        for invalid in (0, -3, True, "5"):
            with self.assertRaises(ValueError):
                self.retriever.search("Vitamin D", top_k=invalid)  # type: ignore[arg-type]

    def test_deterministic_tie_breaking_by_doc_id(self) -> None:
        # Two identical texts with different doc_ids in reverse order should always
        # return lower doc_id (10) before higher doc_id (20).
        tied_docs = [
            {
                "doc_id": 20,
                "title": "Alpha Study",
                "abstract": ["Biomarker gamma increases survival."],
                "searchable_text": "Alpha Study Biomarker gamma increases survival.",
            },
            {
                "doc_id": 10,
                "title": "Alpha Study",
                "abstract": ["Biomarker gamma increases survival."],
                "searchable_text": "Alpha Study Biomarker gamma increases survival.",
            },
            {
                "doc_id": 30,
                "title": "Unrelated Paper",
                "abstract": ["Control group baseline observation."],
                "searchable_text": "Unrelated Paper Control group baseline observation.",
            },
        ]
        tied_retriever = BM25Retriever(tied_docs)
        results = tied_retriever.search("gamma survival", top_k=5)
        self.assertEqual([r["doc_id"] for r in results], [10, 20])
        self.assertAlmostEqual(results[0]["score"], results[1]["score"])


class TestEvaluationEligibilityAndLeakagePrevention(unittest.TestCase):
    """Tests for dev eligibility rules and preventing gold-evidence leakage."""

    def test_eligibility_separation_and_no_gold_leakage_in_queries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            corpus_path = tmp_path / "corpus.jsonl"
            train_path = tmp_path / "claims_train.jsonl"
            dev_path = tmp_path / "claims_dev.jsonl"
            out_dir = tmp_path / "out"

            write_jsonl(
                [
                    {
                        "doc_id": 1,
                        "title": "Vitamin D osteoporosis",
                        "title_normalized": "Vitamin D osteoporosis",
                        "abstract": ["Vitamin D reduces osteoporosis risk."],
                        "abstract_normalized": ["Vitamin D reduces osteoporosis risk."],
                        "searchable_text": "Vitamin D osteoporosis Vitamin D reduces osteoporosis risk.",
                        "sentence_count": 1,
                        "structured": False,
                    },
                    {
                        "doc_id": 2,
                        "title": "Prion appendix study",
                        "title_normalized": "Prion appendix study",
                        "abstract": ["Prion protein detected in human appendix."],
                        "abstract_normalized": ["Prion protein detected in human appendix."],
                        "searchable_text": "Prion appendix study Prion protein detected in human appendix.",
                        "sentence_count": 1,
                        "structured": False,
                    },
                ],
                corpus_path,
            )
            write_jsonl(
                [
                    {
                        "id": 900,
                        "claim": "Train overlap claim.",
                        "claim_normalized": "Train overlap claim.",
                        "split": "train",
                        "annotation_status": "annotated_with_evidence",
                        "has_annotated_evidence": True,
                        "cited_doc_ids": [1],
                        "evidence": {"1": [{"sentences": [0], "label": "SUPPORT"}]},
                    }
                ],
                train_path,
            )
            write_jsonl(
                [
                    {
                        "id": 10,
                        "claim": "Vitamin D reduces osteoporosis.",
                        "claim_normalized": "Vitamin D reduces osteoporosis.",
                        "split": "dev",
                        "annotation_status": "annotated_with_evidence",
                        "has_annotated_evidence": True,
                        "cited_doc_ids": [1],
                        "evidence": {"1": [{"sentences": [0], "label": "SUPPORT"}]},
                    },
                    {
                        "id": 11,
                        "claim": "Train overlap claim.",
                        "claim_normalized": "Train overlap claim.",
                        "split": "dev",
                        "annotation_status": "annotated_with_evidence",
                        "has_annotated_evidence": True,
                        "cited_doc_ids": [2],
                        "evidence": {"2": [{"sentences": [0], "label": "SUPPORT"}]},
                    },
                    {
                        "id": 12,
                        "claim": "Unannotated claim without evidence.",
                        "claim_normalized": "Unannotated claim without evidence.",
                        "split": "dev",
                        "annotation_status": "annotated_no_evidence",
                        "has_annotated_evidence": False,
                        "cited_doc_ids": [2],
                        "evidence": {},
                    },
                ],
                dev_path,
            )

            seen_queries: list[str] = []
            original_search = BM25Retriever.search

            def spy_search(self: BM25Retriever, query: str, top_k: int = 5) -> list[dict]:
                seen_queries.append(query)
                return original_search(self, query, top_k=top_k)

            with patch.object(BM25Retriever, "search", autospec=True, side_effect=spy_search):
                summary = evaluate_bm25_on_dev(
                    corpus_path=corpus_path,
                    dev_claims_path=dev_path,
                    train_claims_path=train_path,
                    output_dir=out_dir,
                    k_values=(1, 3),
                )

            # Retriever must receive strictly claim strings, never doc IDs or evidence dicts.
            self.assertEqual(
                seen_queries,
                [
                    "Vitamin D reduces osteoporosis.",
                    "Train overlap claim.",
                    "Unannotated claim without evidence.",
                ],
            )
            # Only the 2 claims with annotated evidence are included in primary evaluation.
            self.assertEqual(summary["claim_eligibility_counts"]["eligible_with_evidence"], 2)
            self.assertEqual(summary["claim_eligibility_counts"]["excluded_without_evidence"], 1)
            self.assertEqual(summary["primary_evaluation"]["num_queries"], 2)
            # Sensitivity check excludes overlapping claim ID 11, leaving 1 claim.
            self.assertEqual(summary["cross_split_overlap_sensitivity"]["num_queries"], 1)
            self.assertEqual(summary["cross_split_overlap_sensitivity"]["excluded_claim_ids"], [11])


if __name__ == "__main__":
    unittest.main()
