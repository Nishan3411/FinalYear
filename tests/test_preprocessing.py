"""Unit tests for the Phase 3 SciFact preprocessing pipeline."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from src.explore_dataset import load_jsonl
from src.preprocess_dataset import run_preprocessing
from src.preprocessing.prepare_claims import (
    build_verification_examples,
    check_cross_split_leakage,
    prepare_claim_split,
)
from src.preprocessing.prepare_corpus import prepare_corpus_records
from src.preprocessing.text_utils import (
    build_searchable_text,
    normalize_scientific_text,
    normalize_sentences,
    write_jsonl,
)


class TestTextUtilsAndJsonl(unittest.TestCase):
    """Tests for conservative scientific text normalization and JSONL I/O."""

    def test_scientific_text_normalization_whitespace_and_case(self) -> None:
        raw = "  \tCD33   expression   on\n\nMDSCs  drives   IL-10\tsecretion.  "
        expected = "CD33 expression on MDSCs drives IL-10 secretion."
        self.assertEqual(normalize_scientific_text(raw), expected)

    def test_preserves_negation_numbers_units_and_math(self) -> None:
        raw = "  0-dimensional  biomaterials do NOT induce >= 1.5 mg/mL (p = 0.016, +/- 0.24%). "
        normalized = normalize_scientific_text(raw)
        self.assertIn("NOT", normalized)
        self.assertIn("0-dimensional", normalized)
        self.assertIn(">= 1.5 mg/mL", normalized)
        self.assertIn("p = 0.016, +/- 0.24%", normalized)

    def test_normalize_sentences_preserves_boundaries_and_indices(self) -> None:
        sentences = ["  First   sentence. ", "Second\tsentence.\n", "Third  sentence."]
        normalized = normalize_sentences(sentences)
        self.assertEqual(len(normalized), 3)
        self.assertEqual(normalized[0], "First sentence.")
        self.assertEqual(normalized[1], "Second sentence.")
        self.assertEqual(normalized[2], "Third sentence.")
        self.assertEqual(
            build_searchable_text(" Title  Text ", normalized),
            "Title Text First sentence. Second sentence. Third sentence.",
        )

    def test_jsonl_write_and_load_roundtrip(self) -> None:
        records = [
            {"id": 1, "claim": "Alpha cell count >= 5%."},
            {"id": 2, "claim": "Beta cells do not divide."},
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "sample.jsonl"
            written = write_jsonl(records, path)
            self.assertEqual(written, 2)
            loaded = load_jsonl(path)
            self.assertEqual(loaded, records)

    def test_load_jsonl_collects_malformed_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "bad.jsonl"
            path.write_text('{"id": 1}\n{bad json\n[1, 2, 3]\n', encoding="utf-8")
            errors: list[str] = []
            loaded = load_jsonl(path, parse_errors=errors)
            self.assertEqual(loaded, [{"id": 1}])
            self.assertEqual(len(errors), 2)


class TestCorpusAndClaimsPreprocessing(unittest.TestCase):
    """Tests for corpus preprocessing, verification example building, and validation."""

    def setUp(self) -> None:
        self.raw_corpus = [
            {
                "doc_id": 100,
                "title": "  Cellular   Therapy Study  ",
                "abstract": [
                    "Sentence zero. ",
                    "Sentence   one has 5 mg/kg.",
                    "Sentence two does not show effect.",
                ],
                "structured": False,
            },
            {
                "doc_id": 200,
                "title": "Unrelated Cited Paper",
                "abstract": ["Background sentence.", "Conclusion sentence."],
                "structured": True,
            },
        ]
        self.processed_corpus, self.corpus_by_id, self.corpus_stats = prepare_corpus_records(
            self.raw_corpus
        )

    def test_corpus_preserves_ids_sentences_and_searchable_text(self) -> None:
        self.assertEqual(len(self.processed_corpus), 2)
        doc = self.corpus_by_id[100]
        self.assertEqual(doc["doc_id"], 100)
        self.assertEqual(doc["sentence_count"], 3)
        self.assertEqual(doc["abstract"][1], "Sentence   one has 5 mg/kg.")
        self.assertEqual(doc["abstract_normalized"][1], "Sentence one has 5 mg/kg.")
        self.assertTrue(doc["searchable_text"].startswith("Cellular Therapy Study Sentence zero."))

    def test_evidence_extraction_label_mapping_and_multiple_rationales(self) -> None:
        raw_claims = [
            {
                "id": 10,
                "claim": "  Therapy uses 5 mg/kg. ",
                "cited_doc_ids": [100, 200],
                "evidence": {
                    "100": [
                        {"sentences": [2, 0], "label": "CONTRADICT"},
                        {"sentences": [1], "label": "SUPPORT"},
                    ]
                },
            }
        ]
        processed_claims, _ = prepare_claim_split(raw_claims, "train", is_labeled=True)
        examples, stats = build_verification_examples(processed_claims, self.corpus_by_id, "train")

        # 2 rationale groups on doc 100 + 1 annotation-derived NEI on cited doc 200
        self.assertEqual(len(examples), 3)
        self.assertEqual(stats["rationale_group_count"], 2)
        self.assertEqual(stats["annotation_derived_nei_count"], 1)

        rat0 = examples[0]
        self.assertEqual(rat0["label"], "REFUTES")
        self.assertEqual(rat0["original_label"], "CONTRADICT")
        # Combined in original document order [0, 2] even though input was [2, 0]
        self.assertEqual(rat0["evidence_sentence_indices"], [0, 2])
        self.assertEqual(
            rat0["evidence_text"],
            "Sentence zero. Sentence two does not show effect.",
        )
        self.assertTrue(rat0["is_gold_rationale"])
        self.assertFalse(rat0["is_annotation_derived_nei"])
        self.assertEqual(rat0["context_type"], "gold_rationale")

        rat1 = examples[1]
        self.assertEqual(rat1["label"], "SUPPORTS")
        self.assertEqual(rat1["original_label"], "SUPPORT")
        self.assertEqual(rat1["evidence_sentence_indices"], [1])

        nei = examples[2]
        self.assertEqual(nei["doc_id"], 200)
        self.assertEqual(nei["label"], "NOT_ENOUGH_INFO")
        self.assertIsNone(nei["original_label"])
        self.assertFalse(nei["is_gold_rationale"])
        self.assertTrue(nei["is_annotation_derived_nei"])
        self.assertEqual(nei["context_type"], "full_abstract_annotation_derived_nei")
        self.assertEqual(nei["evidence_text"], "Background sentence. Conclusion sentence.")

    def test_invalid_document_reference_is_reported(self) -> None:
        raw_claims = [
            {
                "id": 11,
                "claim": "Missing doc test.",
                "cited_doc_ids": [999],
                "evidence": {"999": [{"sentences": [0], "label": "SUPPORT"}]},
            }
        ]
        processed_claims, _ = prepare_claim_split(raw_claims, "dev", is_labeled=True)
        examples, stats = build_verification_examples(processed_claims, self.corpus_by_id, "dev")

        self.assertEqual(len(examples), 0)
        # Missing once in evidence and once as cited_doc_id? No: 999 was seen in evidence_doc_ids_seen.
        self.assertEqual(stats["missing_document_reference_count"], 1)
        self.assertEqual(stats["skipped_example_count"], 1)

    def test_invalid_sentence_index_is_reported(self) -> None:
        raw_claims = [
            {
                "id": 12,
                "claim": "Out of bounds sentence index test.",
                "cited_doc_ids": [100],
                "evidence": {"100": [{"sentences": [0, 99], "label": "SUPPORT"}]},
            }
        ]
        processed_claims, _ = prepare_claim_split(raw_claims, "train", is_labeled=True)
        examples, stats = build_verification_examples(processed_claims, self.corpus_by_id, "train")

        self.assertEqual(len(examples), 0)
        self.assertEqual(stats["invalid_sentence_index_count"], 1)
        self.assertEqual(stats["skipped_example_count"], 1)

    def test_unlabeled_test_claims_receive_no_labels_and_reject_verification_build(self) -> None:
        raw_test = [{"id": 50, "claim": "Unlabeled   scientific claim."}]
        processed_test, stats = prepare_claim_split(raw_test, "test", is_labeled=False)

        self.assertEqual(stats["processed_count"], 1)
        record = processed_test[0]
        self.assertEqual(record["annotation_status"], "unlabeled_test")
        self.assertNotIn("evidence", record)
        self.assertNotIn("label", record)

        with self.assertRaises(ValueError):
            build_verification_examples(processed_test, self.corpus_by_id, "test")

    def test_split_preservation_and_leakage_detection(self) -> None:
        train_claims, _ = prepare_claim_split(
            [{"id": 1, "claim": "Shared   claim text.", "cited_doc_ids": [100], "evidence": {}}],
            "train",
            is_labeled=True,
        )
        dev_claims, _ = prepare_claim_split(
            [{"id": 1, "claim": "Shared claim text.", "cited_doc_ids": [200], "evidence": {}}],
            "dev",
            is_labeled=True,
        )
        test_claims, _ = prepare_claim_split(
            [{"id": 3, "claim": "Unique test claim."}],
            "test",
            is_labeled=False,
        )

        leakage = check_cross_split_leakage(train_claims, dev_claims, test_claims)
        self.assertTrue(leakage["has_claim_id_overlap"])
        self.assertEqual(leakage["claim_id_overlaps"]["train_dev"], [1])
        self.assertEqual(leakage["normalized_claim_text_overlap_counts"]["train_dev"], 1)
        # Ensure original splits were not mutated or combined
        self.assertEqual(len(train_claims), 1)
        self.assertEqual(len(dev_claims), 1)
        self.assertEqual(len(test_claims), 1)

    def test_pipeline_reproducibility(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            raw_dir = tmp_path / "raw"
            out_a = tmp_path / "out_a"
            out_b = tmp_path / "out_b"

            write_jsonl(self.raw_corpus, raw_dir / "corpus.jsonl")
            write_jsonl(
                [
                    {
                        "id": 1,
                        "claim": "Sentence one has 5 mg/kg.",
                        "cited_doc_ids": [100],
                        "evidence": {"100": [{"sentences": [1], "label": "SUPPORT"}]},
                    }
                ],
                raw_dir / "claims_train.jsonl",
            )
            write_jsonl(
                [
                    {
                        "id": 2,
                        "claim": "No evidence claim.",
                        "cited_doc_ids": [200],
                        "evidence": {},
                    }
                ],
                raw_dir / "claims_dev.jsonl",
            )
            write_jsonl([{"id": 3, "claim": "Test claim."}], raw_dir / "claims_test.jsonl")

            run_preprocessing(data_dir=raw_dir, output_dir=out_a)
            run_preprocessing(data_dir=raw_dir, output_dir=out_b)

            for filename in (
                "corpus.jsonl",
                "claims_train.jsonl",
                "claims_dev.jsonl",
                "claims_test.jsonl",
                "verification_train.jsonl",
                "verification_dev.jsonl",
            ):
                self.assertEqual(
                    (out_a / filename).read_text(encoding="utf-8"),
                    (out_b / filename).read_text(encoding="utf-8"),
                    msg=f"Mismatch in reproducible output for {filename}",
                )


if __name__ == "__main__":
    unittest.main()
