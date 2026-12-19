"""Information retrieval evaluation metrics for document-level evidence retrieval.

All metrics assume binary relevance (`doc_id in relevant_ids`) and guard against
duplicate retrieved document IDs by rewarding only the first occurrence of each
relevant document within the top-K ranking.
"""

from __future__ import annotations

import math
from typing import Any, Hashable, Iterable, Sequence


DEFAULT_K_VALUES: tuple[int, ...] = (1, 3, 5, 10, 20)


def _validate_inputs(
    retrieved_ids: Sequence[Hashable],
    relevant_ids: Iterable[Hashable],
    k: int,
) -> tuple[list[Hashable], set[Hashable]]:
    """Validate metric inputs and convert `relevant_ids` into a set."""
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError(f"'k' must be a positive integer, got {k!r}")

    relevant_set = set(relevant_ids)
    if not relevant_set:
        raise ValueError("Cannot compute retrieval metrics with an empty relevant_ids set.")

    return list(retrieved_ids[:k]), relevant_set


def _binary_relevance_flags(top_k_ids: Sequence[Hashable], relevant_set: set[Hashable]) -> list[int]:
    """Convert top-K retrieved doc IDs into binary relevance flags (0 or 1).

    Duplicate retrieved document IDs receive 1 only at their earliest rank so
    a retriever cannot inflate scores by repeating the same relevant document.
    """
    seen: set[Hashable] = set()
    flags: list[int] = []
    for doc_id in top_k_ids:
        if doc_id in relevant_set and doc_id not in seen:
            flags.append(1)
            seen.add(doc_id)
        else:
            flags.append(0)
    return flags


def precision_at_k(
    retrieved_ids: Sequence[Hashable],
    relevant_ids: Iterable[Hashable],
    k: int,
) -> float:
    """Compute Precision@K.

    Mathematical definition:
        Precision@K = |{unique relevant docs in top K}| / K

    Beginner-friendly explanation:
        Out of the top K documents returned by the retriever, what fraction
        are actually relevant?
    """
    top_k, relevant_set = _validate_inputs(retrieved_ids, relevant_ids, k)
    flags = _binary_relevance_flags(top_k, relevant_set)
    return sum(flags) / float(k)


def recall_at_k(
    retrieved_ids: Sequence[Hashable],
    relevant_ids: Iterable[Hashable],
    k: int,
) -> float:
    """Compute Recall@K.

    Mathematical definition:
        Recall@K = |{unique relevant docs in top K}| / |{all relevant docs}|

    Beginner-friendly explanation:
        Out of all true evidence documents for a claim, what fraction did the
        retriever successfully find within its top K results?
    """
    top_k, relevant_set = _validate_inputs(retrieved_ids, relevant_ids, k)
    flags = _binary_relevance_flags(top_k, relevant_set)
    return sum(flags) / float(len(relevant_set))


def hit_rate_at_k(
    retrieved_ids: Sequence[Hashable],
    relevant_ids: Iterable[Hashable],
    k: int,
) -> float:
    """Compute Hit Rate@K (binary success at cutoff K).

    Mathematical definition:
        HitRate@K = 1 if |{relevant docs in top K}| >= 1 else 0

    Beginner-friendly explanation:
        Did the retriever find at least one true evidence document anywhere in
        the top K results? (1.0 = yes, 0.0 = no; averaged over queries this is
        the percentage of claims with at least one relevant hit in top K.)
    """
    top_k, relevant_set = _validate_inputs(retrieved_ids, relevant_ids, k)
    flags = _binary_relevance_flags(top_k, relevant_set)
    return 1.0 if sum(flags) > 0 else 0.0


def reciprocal_rank_at_k(
    retrieved_ids: Sequence[Hashable],
    relevant_ids: Iterable[Hashable],
    k: int,
) -> float:
    """Compute Reciprocal Rank@K (single-query component of MRR@K).

    Mathematical definition:
        RR@K = 1 / rank_first_relevant  (if found within top K, else 0)

    Beginner-friendly explanation:
        How high up is the very first true evidence document? Rank 1 gives 1.0,
        rank 2 gives 0.5, rank 3 gives 0.333, and missing it in top K gives 0.0.
        Averaging RR@K across queries gives Mean Reciprocal Rank (MRR@K).
    """
    top_k, relevant_set = _validate_inputs(retrieved_ids, relevant_ids, k)
    flags = _binary_relevance_flags(top_k, relevant_set)
    for rank, is_rel in enumerate(flags, start=1):
        if is_rel == 1:
            return 1.0 / float(rank)
    return 0.0


def average_precision_at_k(
    retrieved_ids: Sequence[Hashable],
    relevant_ids: Iterable[Hashable],
    k: int,
) -> float:
    """Compute Average Precision@K (single-query component of MAP@K).

    Mathematical definition:
        AP@K = (1 / min(|Relevant|, K)) * sum_{i=1}^{|top_K|} (Precision@i * rel_i)

    Beginner-friendly explanation:
        Measures both whether relevant documents appear in the top K and how
        early each relevant document is ranked. Averaging AP@K across queries
        produces Mean Average Precision (MAP@K).
    """
    top_k, relevant_set = _validate_inputs(retrieved_ids, relevant_ids, k)
    flags = _binary_relevance_flags(top_k, relevant_set)
    normalizer = float(min(len(relevant_set), k))

    relevant_seen = 0
    precision_sum = 0.0
    for rank, is_rel in enumerate(flags, start=1):
        if is_rel == 1:
            relevant_seen += 1
            precision_sum += relevant_seen / float(rank)

    return precision_sum / normalizer


def ndcg_at_k(
    retrieved_ids: Sequence[Hashable],
    relevant_ids: Iterable[Hashable],
    k: int,
) -> float:
    """Compute Normalized Discounted Cumulative Gain (NDCG@K) with binary relevance.

    Mathematical definition:
        DCG@K  = sum_{i=1}^{|top_K|} rel_i / log2(i + 1)
        IDCG@K = sum_{i=1}^{min(|Relevant|, K)} 1 / log2(i + 1)
        NDCG@K = DCG@K / IDCG@K

    Beginner-friendly explanation:
        Awards full points for relevant documents placed at the top and
        logarithmically discounts relevant documents appearing lower down,
        normalized against the best possible ranking of length K.
    """
    top_k, relevant_set = _validate_inputs(retrieved_ids, relevant_ids, k)
    flags = _binary_relevance_flags(top_k, relevant_set)

    dcg = sum(
        is_rel / math.log2(rank + 1)
        for rank, is_rel in enumerate(flags, start=1)
        if is_rel == 1
    )
    ideal_hits = min(len(relevant_set), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def compute_query_metrics(
    retrieved_ids: Sequence[Hashable],
    relevant_ids: Iterable[Hashable],
    k_values: Sequence[Hashable] = DEFAULT_K_VALUES,
) -> dict[int, dict[str, float]]:
    """Compute all retrieval metrics across requested K cutoffs for one query."""
    metrics_by_k: dict[int, dict[str, float]] = {}
    for k in k_values:
        metrics_by_k[k] = {
            "precision": precision_at_k(retrieved_ids, relevant_ids, k),
            "recall": recall_at_k(retrieved_ids, relevant_ids, k),
            "hit_rate": hit_rate_at_k(retrieved_ids, relevant_ids, k),
            "mrr": reciprocal_rank_at_k(retrieved_ids, relevant_ids, k),
            "map": average_precision_at_k(retrieved_ids, relevant_ids, k),
            "ndcg": ndcg_at_k(retrieved_ids, relevant_ids, k),
        }
    return metrics_by_k


def evaluate_retrieval_predictions(
    query_records: Sequence[dict[str, Any]],
    k_values: Sequence[Hashable] = DEFAULT_K_VALUES,
) -> dict[str, Any]:
    """Compute macro-averaged and per-query retrieval metrics.

    Args:
        query_records: Sequence of dictionaries each containing
            `retrieved_doc_ids` and `relevant_doc_ids` (non-empty).
        k_values: Cutoffs to evaluate.

    Returns:
        Dictionary with `num_queries`, `metrics_by_k`, and `per_query_metrics`.

    Raises:
        ValueError: If `query_records` is empty.
    """
    if not query_records:
        raise ValueError("Cannot evaluate retrieval metrics on an empty list of queries.")

    metric_names = ("precision", "recall", "hit_rate", "mrr", "map", "ndcg")
    totals_by_k: dict[int, dict[str, float]] = {
        k: {name: 0.0 for name in metric_names} for k in k_values
    }
    per_query_metrics: list[dict[str, Any]] = []

    for record in query_records:
        q_metrics = compute_query_metrics(
            retrieved_ids=record["retrieved_doc_ids"],
            relevant_ids=record["relevant_doc_ids"],
            k_values=k_values,
        )
        for k in k_values:
            for name in metric_names:
                totals_by_k[k][name] += q_metrics[k][name]

        per_query_metrics.append(
            {
                "claim_id": record.get("claim_id"),
                "metrics_by_k": {str(k): vals for k, vals in q_metrics.items()},
            }
        )

    num_queries = float(len(query_records))
    macro_metrics_by_k: dict[str, dict[str, float]] = {
        str(k): {name: totals_by_k[k][name] / num_queries for name in metric_names}
        for k in k_values
    }

    return {
        "num_queries": len(query_records),
        "metrics_by_k": macro_metrics_by_k,
        "per_query_metrics": per_query_metrics,
    }
