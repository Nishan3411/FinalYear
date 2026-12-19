"""Evaluation pipeline for the Phase 4 BM25 baseline on SciFact dev claims."""

from __future__ import annotations

import csv
from pathlib import Path
import time
from typing import Any

from src.explore_dataset import get_project_root, load_jsonl
from src.preprocessing.prepare_claims import check_cross_split_leakage
from src.preprocessing.text_utils import write_json, write_jsonl
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.metrics import (
    DEFAULT_K_VALUES,
    compute_query_metrics,
    evaluate_retrieval_predictions,
)


def extract_ground_truth_doc_ids(claim_record: dict[str, Any]) -> list[int]:
    """Extract sorted ground-truth evidence `doc_id`s for evaluation scoring only."""
    evidence = claim_record.get("evidence") or {}
    return sorted(int(doc_id_key) for doc_id_key in evidence.keys())


def find_train_overlapping_dev_claim_ids(
    train_claims: list[dict[str, Any]],
    dev_claims: list[dict[str, Any]],
) -> set[int]:
    """Identify dev claim IDs whose normalized text also appears in train."""
    leakage = check_cross_split_leakage(train_claims, dev_claims, test_claims=[])
    overlapping_ids: set[int] = set()
    for item in leakage["normalized_claim_text_overlaps"]["train_dev"]:
        overlapping_ids.update(item["dev_claim_ids"])
    return overlapping_ids


def write_metrics_csv(
    primary_metrics_by_k: dict[str, dict[str, float]],
    sensitivity_metrics_by_k: dict[str, dict[str, float]],
    output_path: Path,
) -> None:
    """Write primary and overlap-excluded sensitivity metrics to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "evaluation_set",
        "k",
        "precision",
        "recall",
        "hit_rate",
        "mrr",
        "map",
        "ndcg",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for eval_name, metrics_map in (
            ("primary_eligible_dev", primary_metrics_by_k),
            ("sensitivity_excluding_train_overlap", sensitivity_metrics_by_k),
        ):
            for k_str, vals in metrics_map.items():
                writer.writerow(
                    {
                        "evaluation_set": eval_name,
                        "k": int(k_str),
                        "precision": f"{vals['precision']:.6f}",
                        "recall": f"{vals['recall']:.6f}",
                        "hit_rate": f"{vals['hit_rate']:.6f}",
                        "mrr": f"{vals['mrr']:.6f}",
                        "map": f"{vals['map']:.6f}",
                        "ndcg": f"{vals['ndcg']:.6f}",
                    }
                )


def format_evaluation_summary_markdown(metrics_payload: dict[str, Any]) -> str:
    """Render a clean Markdown summary of the BM25 evaluation results."""
    cfg = metrics_payload["evaluation_configuration"]
    counts = metrics_payload["claim_eligibility_counts"]
    timing = metrics_payload["timing_and_corpus_stats"]
    primary = metrics_payload["primary_evaluation"]["metrics_by_k"]
    sensitivity = metrics_payload["cross_split_overlap_sensitivity"]["metrics_by_k"]
    excluded = metrics_payload["excluded_no_evidence_claims_summary"]
    failures = metrics_payload["failed_retrieval_examples"]

    lines: list[str] = [
        "# Phase 4 BM25 Baseline Evaluation Summary",
        "",
        "## 1. Evaluation Configuration & Corpus Statistics",
        f"- **Retriever:** `{cfg['retriever']}` (`k1={cfg['k1']}`, `b={cfg['b']}`)",
        f"- **Tokenizer:** `{cfg['tokenizer']}`",
        f"- **Corpus Size:** {timing['corpus_size']:,} abstracts",
        f"- **Vocabulary Size:** {timing['vocabulary_size']:,} unique tokens",
        f"- **Average Document Length:** {timing['average_doc_length']:.2f} tokens",
        f"- **Index Construction Time:** {timing['index_build_time_seconds']:.4f} s",
        f"- **Average Query Latency (all 300 dev claims):** {timing['avg_query_latency_ms']:.3f} ms/query",
        "",
        "## 2. Development Split Eligibility",
        f"- **Total Dev Claims:** {counts['total_dev_claims']}",
        f"- **Primary Eligible Claims (with annotated evidence):** {counts['eligible_with_evidence']}",
        f"- **Excluded Claims (no annotated evidence, reported separately):** {counts['excluded_without_evidence']}",
        f"- **Train-Overlap Dev Claims Excluded in Sensitivity Check:** {counts['overlapping_with_train_in_eligible']}",
        "",
        "## 3. Primary Retrieval Metrics (188 Eligible Dev Claims)",
        "| K | Precision@K | Recall@K | Hit Rate@K | MRR@K | MAP@K | NDCG@K |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k_str, vals in primary.items():
        lines.append(
            f"| {k_str} | {vals['precision']:.4f} | {vals['recall']:.4f} | "
            f"{vals['hit_rate']:.4f} | {vals['mrr']:.4f} | {vals['map']:.4f} | {vals['ndcg']:.4f} |"
        )

    lines.extend(
        [
            "",
            f"## 4. Cross-Split Overlap Sensitivity ({metrics_payload['cross_split_overlap_sensitivity']['num_queries']} Non-Overlapping Eligible Dev Claims)",
            "| K | Precision@K | Recall@K | Hit Rate@K | MRR@K | MAP@K | NDCG@K |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for k_str, vals in sensitivity.items():
        lines.append(
            f"| {k_str} | {vals['precision']:.4f} | {vals['recall']:.4f} | "
            f"{vals['hit_rate']:.4f} | {vals['mrr']:.4f} | {vals['map']:.4f} | {vals['ndcg']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 5. Excluded Claims Without Annotated Evidence (112 Claims)",
            f"- **Claims returning >= 1 lexical candidate:** {excluded['claims_with_non_empty_results']} / {excluded['total_excluded_claims']}",
            f"- **Claims returning 0 lexical candidates:** {excluded['claims_with_empty_results']} / {excluded['total_excluded_claims']}",
            f"- **Mean Top-1 BM25 Score:** {excluded['mean_top1_score']:.4f}",
            "- **Note:** Excluded from primary recall/MRR/NDCG metrics because no gold evidence documents exist in SciFact.",
            "",
            f"## 6. Failed Retrieval Examples (Recall@20 == 0: {len(failures['at_k20'])} claims; showing up to 5)",
        ]
    )
    for idx, fail in enumerate(failures["at_k20"][:5], start=1):
        lines.append(f"### Failure {idx} — Claim ID {fail['claim_id']}")
        lines.append(f"- **Claim:** {fail['claim']}")
        lines.append(f"- **Gold Evidence Doc IDs:** {fail['ground_truth_doc_ids']} ({fail['ground_truth_titles']})")
        top_preview = [
            f"{doc['doc_id']} (score={doc['score']:.2f}: {doc['title']})"
            for doc in fail["top_retrieved"][:3]
        ]
        lines.append(f"- **Top-3 Retrieved:** {top_preview}")
        lines.append("")

    lines.extend(
        [
            "## 7. Known Limitations",
            "- BM25 relies purely on exact lexical token overlap; paraphrased claims or synonyms often fail to retrieve gold abstracts.",
            "- High BM25 scores measure lexical similarity only, not whether the abstract supports or refutes the claim.",
            "- Retrieval operates at the document (abstract) level; sentence-level selection and stance verification occur in later phases.",
        ]
    )
    return "\n".join(lines) + "\n"


def evaluate_bm25_on_dev(
    corpus_path: Path | None = None,
    dev_claims_path: Path | None = None,
    train_claims_path: Path | None = None,
    output_dir: Path | None = None,
    k1: float = 1.5,
    b: float = 0.75,
    k_values: tuple[int, ...] = DEFAULT_K_VALUES,
) -> dict[str, Any]:
    """Run full BM25 evaluation on SciFact development claims and save artifacts."""
    project_root = get_project_root()
    resolved_corpus = corpus_path or (project_root / "data" / "processed" / "corpus.jsonl")
    resolved_dev = dev_claims_path or (project_root / "data" / "processed" / "claims_dev.jsonl")
    resolved_train = train_claims_path or (project_root / "data" / "processed" / "claims_train.jsonl")
    resolved_out = output_dir or (project_root / "outputs" / "bm25")
    resolved_out.mkdir(parents=True, exist_ok=True)

    retriever = BM25Retriever.from_jsonl(resolved_corpus, k1=k1, b=b)
    dev_claims = load_jsonl(resolved_dev)
    train_claims = load_jsonl(resolved_train)

    overlapping_dev_ids = find_train_overlapping_dev_claim_ids(train_claims, dev_claims)
    max_k = max(k_values)

    eligible_eval_records: list[dict[str, Any]] = []
    sensitivity_eval_records: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    excluded_claims_info: list[dict[str, Any]] = []
    query_latencies_seconds: list[float] = []

    for claim_record in dev_claims:
        claim_id = claim_record["id"]
        # Pass ONLY the claim text to the retriever (never cited_doc_ids or evidence).
        query_text = claim_record["claim"]

        start_q = time.perf_counter()
        results = retriever.search(query_text, top_k=max_k)
        latency_s = time.perf_counter() - start_q
        query_latencies_seconds.append(latency_s)

        retrieved_doc_ids = [item["doc_id"] for item in results]
        retrieved_docs_compact = [
            {
                "rank": item["rank"],
                "doc_id": item["doc_id"],
                "title": item["title"],
                "score": round(item["score"], 6),
            }
            for item in results
        ]

        has_evidence = bool(claim_record.get("has_annotated_evidence"))
        if has_evidence:
            ground_truth_doc_ids = extract_ground_truth_doc_ids(claim_record)
            per_claim_metrics = compute_query_metrics(
                retrieved_ids=retrieved_doc_ids,
                relevant_ids=ground_truth_doc_ids,
                k_values=k_values,
            )
            eval_item = {
                "claim_id": claim_id,
                "retrieved_doc_ids": retrieved_doc_ids,
                "relevant_doc_ids": ground_truth_doc_ids,
            }
            eligible_eval_records.append(eval_item)
            if claim_id not in overlapping_dev_ids:
                sensitivity_eval_records.append(eval_item)

            prediction_rows.append(
                {
                    "claim_id": claim_id,
                    "claim": query_text,
                    "eligible_for_primary_eval": True,
                    "overlaps_with_train_text": claim_id in overlapping_dev_ids,
                    "ground_truth_doc_ids": ground_truth_doc_ids,
                    "retrieved_doc_ids": retrieved_doc_ids,
                    "retrieved_results": retrieved_docs_compact,
                    "query_latency_ms": round(latency_s * 1000.0, 4),
                    "metrics_by_k": {str(k): vals for k, vals in per_claim_metrics.items()},
                }
            )
        else:
            top1_score = results[0]["score"] if results else 0.0
            excluded_claims_info.append(
                {
                    "claim_id": claim_id,
                    "num_retrieved": len(results),
                    "top1_score": top1_score,
                }
            )
            prediction_rows.append(
                {
                    "claim_id": claim_id,
                    "claim": query_text,
                    "eligible_for_primary_eval": False,
                    "overlaps_with_train_text": claim_id in overlapping_dev_ids,
                    "ground_truth_doc_ids": [],
                    "retrieved_doc_ids": retrieved_doc_ids,
                    "retrieved_results": retrieved_docs_compact,
                    "query_latency_ms": round(latency_s * 1000.0, 4),
                    "metrics_by_k": None,
                }
            )

    primary_eval = evaluate_retrieval_predictions(eligible_eval_records, k_values=k_values)
    sensitivity_eval = evaluate_retrieval_predictions(sensitivity_eval_records, k_values=k_values)

    # Identify failed retrieval cases at K=5 (if evaluated) and at max_k (K=20 by default).
    max_k_str = str(max_k)
    failed_k5: list[dict[str, Any]] = []
    failed_max_k: list[dict[str, Any]] = []
    for row in prediction_rows:
        if not row["eligible_for_primary_eval"]:
            continue
        m = row["metrics_by_k"]
        r5 = m["5"]["recall"] if "5" in m else None
        rmax = m[max_k_str]["recall"]
        if (r5 is not None and r5 == 0.0) or rmax == 0.0:
            gt_titles = [
                (retriever.get_document_by_id(doc_id) or {}).get("title", "")
                for doc_id in row["ground_truth_doc_ids"]
            ]
            failure_entry = {
                "claim_id": row["claim_id"],
                "claim": row["claim"],
                "ground_truth_doc_ids": row["ground_truth_doc_ids"],
                "ground_truth_titles": gt_titles,
                "recall_at_5": r5,
                f"recall_at_{max_k}": rmax,
                "top_retrieved": row["retrieved_results"][:5],
            }
            if r5 is not None and r5 == 0.0:
                failed_k5.append(failure_entry)
            if rmax == 0.0:
                failed_max_k.append(failure_entry)

    non_empty_excluded = sum(1 for item in excluded_claims_info if item["num_retrieved"] > 0)
    mean_top1_excluded = (
        sum(item["top1_score"] for item in excluded_claims_info) / len(excluded_claims_info)
        if excluded_claims_info
        else 0.0
    )

    avg_latency_s = sum(query_latencies_seconds) / len(query_latencies_seconds)
    eligible_overlapping_ids = sorted(
        row["claim_id"]
        for row in prediction_rows
        if row["eligible_for_primary_eval"] and row["overlaps_with_train_text"]
    )

    metrics_payload: dict[str, Any] = {
        "evaluation_configuration": {
            "retriever": "rank_bm25.BM25Okapi",
            "k1": retriever.k1,
            "b": retriever.b,
            "tokenizer": "src.retrieval.tokenizer.tokenize_scientific_text",
            "k_values": list(k_values),
            "retrieval_scope": "entire_corpus_without_cited_doc_ids_or_gold_evidence",
            "tuned_on_dev": False,
        },
        "timing_and_corpus_stats": {
            "corpus_size": retriever.corpus_size,
            "vocabulary_size": retriever.vocabulary_size,
            "average_doc_length": retriever.average_doc_length,
            "index_build_time_seconds": retriever.index_build_time_seconds,
            "total_queries_executed": len(dev_claims),
            "avg_query_latency_ms": avg_latency_s * 1000.0,
            "total_query_time_seconds": sum(query_latencies_seconds),
        },
        "claim_eligibility_counts": {
            "total_dev_claims": len(dev_claims),
            "eligible_with_evidence": len(eligible_eval_records),
            "excluded_without_evidence": len(excluded_claims_info),
            "overlapping_with_train_total": sorted(overlapping_dev_ids),
            "overlapping_with_train_in_eligible": len(eligible_overlapping_ids),
            "overlapping_eligible_claim_ids": eligible_overlapping_ids,
        },
        "primary_evaluation": primary_eval,
        "cross_split_overlap_sensitivity": {
            "excluded_claim_ids": eligible_overlapping_ids,
            **sensitivity_eval,
        },
        "excluded_no_evidence_claims_summary": {
            "total_excluded_claims": len(excluded_claims_info),
            "claims_with_non_empty_results": non_empty_excluded,
            "claims_with_empty_results": len(excluded_claims_info) - non_empty_excluded,
            "mean_top1_score": mean_top1_excluded,
        },
        "failed_retrieval_examples": {
            "count_recall_at_5_zero": len(failed_k5),
            f"count_recall_at_{max_k}_zero": len(failed_max_k),
            "at_k20": failed_max_k,
        },
    }

    write_jsonl(prediction_rows, resolved_out / "dev_predictions.jsonl")
    write_json(metrics_payload, resolved_out / "metrics.json")
    write_metrics_csv(
        primary_eval["metrics_by_k"],
        sensitivity_eval["metrics_by_k"],
        resolved_out / "metrics.csv",
    )
    (resolved_out / "evaluation_summary.md").write_text(
        format_evaluation_summary_markdown(metrics_payload),
        encoding="utf-8",
    )

    return metrics_payload


def main() -> None:
    """Run BM25 evaluation on SciFact dev split and print summary."""
    summary = evaluate_bm25_on_dev()
    timing = summary["timing_and_corpus_stats"]
    primary = summary["primary_evaluation"]["metrics_by_k"]

    print("\n" + "=" * 72)
    print("PHASE 4 BM25 EVALUATION COMPLETE")
    print("=" * 72)
    print(f"Corpus docs       : {timing['corpus_size']:,}")
    print(f"Vocabulary size   : {timing['vocabulary_size']:,}")
    print(f"Index build time  : {timing['index_build_time_seconds']:.4f} s")
    print(f"Avg query latency : {timing['avg_query_latency_ms']:.3f} ms")
    print(
        f"Eligible claims   : {summary['claim_eligibility_counts']['eligible_with_evidence']} "
        f"(excluded no-evidence: {summary['claim_eligibility_counts']['excluded_without_evidence']})"
    )
    print("\nPrimary Metrics:")
    for k_str, vals in primary.items():
        print(
            f"  K={int(k_str):<2} | P={vals['precision']:.4f} | R={vals['recall']:.4f} | "
            f"Hit={vals['hit_rate']:.4f} | MRR={vals['mrr']:.4f} | "
            f"MAP={vals['map']:.4f} | NDCG={vals['ndcg']:.4f}"
        )


if __name__ == "__main__":
    main()
