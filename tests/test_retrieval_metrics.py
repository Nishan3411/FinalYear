"""Unit tests for retrieval evaluation metrics (Precision, Recall, Hit, MRR, MAP, NDCG)."""

from __future__ import annotations

import math
import unittest

from src.retrieval.metrics import (
    average_precision_at_k,
    evaluate_retrieval_predictions,
    hit_rate_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)


class TestRetrievalMetrics(unittest.TestCase):
    """Tests for retrieval metric formulas, multiple relevant docs, and duplicate handling."""

    def test_known_single_relevant_example(self) -> None:
        # Relevant doc 30 is retrieved at rank 2.
        retrieved = [10, 30, 40, 50]
        relevant = {30}

        self.assertAlmostEqual(precision_at_k(retrieved, relevant, 1), 0.0)
        self.assertAlmostEqual(recall_at_k(retrieved, relevant, 1), 0.0)
        self.assertAlmostEqual(hit_rate_at_k(retrieved, relevant, 1), 0.0)
        self.assertAlmostEqual(reciprocal_rank_at_k(retrieved, relevant, 1), 0.0)

        self.assertAlmostEqual(precision_at_k(retrieved, relevant, 3), 1.0 / 3.0)
        self.assertAlmostEqual(recall_at_k(retrieved, relevant, 3), 1.0)
        self.assertAlmostEqual(hit_rate_at_k(retrieved, relevant, 3), 1.0)
        self.assertAlmostEqual(reciprocal_rank_at_k(retrieved, relevant, 3), 0.5)
        self.assertAlmostEqual(average_precision_at_k(retrieved, relevant, 3), 0.5)

        expected_ndcg_3 = (1.0 / math.log2(3)) / (1.0 / math.log2(2))
        self.assertAlmostEqual(ndcg_at_k(retrieved, relevant, 3), expected_ndcg_3)

    def test_multiple_relevant_documents(self) -> None:
        # Relevant docs 100 and 300 at ranks 1 and 3 out of 3 total relevant docs {100, 300, 500}.
        retrieved = [100, 200, 300, 400]
        relevant = {100, 300, 500}

        self.assertAlmostEqual(precision_at_k(retrieved, relevant, 4), 2.0 / 4.0)
        self.assertAlmostEqual(recall_at_k(retrieved, relevant, 4), 2.0 / 3.0)
        self.assertAlmostEqual(hit_rate_at_k(retrieved, relevant, 4), 1.0)
        self.assertAlmostEqual(reciprocal_rank_at_k(retrieved, relevant, 4), 1.0)

        # AP@4 = ((1/1) + (2/3)) / min(3, 4) = (5/3) / 3 = 5/9
        self.assertAlmostEqual(average_precision_at_k(retrieved, relevant, 4), 5.0 / 9.0)

        dcg = (1.0 / math.log2(2)) + (1.0 / math.log2(4))
        idcg = (1.0 / math.log2(2)) + (1.0 / math.log2(3)) + (1.0 / math.log2(4))
        self.assertAlmostEqual(ndcg_at_k(retrieved, relevant, 4), dcg / idcg)

    def test_duplicate_retrieved_doc_ids_are_not_double_counted(self) -> None:
        # Doc 10 appears twice in top 3; only rank 1 counts as relevant.
        retrieved = [10, 10, 20]
        relevant = {10, 20}

        self.assertAlmostEqual(precision_at_k(retrieved, relevant, 2), 0.5)
        self.assertAlmostEqual(recall_at_k(retrieved, relevant, 2), 0.5)
        self.assertAlmostEqual(precision_at_k(retrieved, relevant, 3), 2.0 / 3.0)
        self.assertAlmostEqual(recall_at_k(retrieved, relevant, 3), 1.0)
        # AP@3: hits at rank 1 (1/1) and rank 3 (2/3), divided by min(2, 3) = 2
        self.assertAlmostEqual(average_precision_at_k(retrieved, relevant, 3), (1.0 + 2.0 / 3.0) / 2.0)

    def test_macro_averaging_and_validation(self) -> None:
        queries = [
            {"claim_id": 1, "retrieved_doc_ids": [10, 20], "relevant_doc_ids": [10]},
            {"claim_id": 2, "retrieved_doc_ids": [30, 40], "relevant_doc_ids": [40]},
        ]
        eval_res = evaluate_retrieval_predictions(queries, k_values=(1, 2))
        self.assertEqual(eval_res["num_queries"], 2)
        self.assertAlmostEqual(eval_res["metrics_by_k"]["1"]["recall"], 0.5)
        self.assertAlmostEqual(eval_res["metrics_by_k"]["2"]["recall"], 1.0)
        self.assertAlmostEqual(eval_res["metrics_by_k"]["2"]["mrr"], 0.75)

        with self.assertRaises(ValueError):
            precision_at_k([1, 2], set(), k=1)
        with self.assertRaises(ValueError):
            precision_at_k([1, 2], {1}, k=0)


if __name__ == "__main__":
    unittest.main()
