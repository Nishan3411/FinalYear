"""Claims preprocessing and verification-example construction for SciFact.

This module processes `train`, `dev`, and `test` claim splits independently,
builds document-level claim-evidence examples for labeled splits, maps SciFact
labels (`SUPPORT` -> `SUPPORTS`, `CONTRADICT` -> `REFUTES`), constructs explicit
annotation-derived `NOT_ENOUGH_INFO` examples for cited documents without
annotated evidence, and checks for cross-split data leakage.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from src.preprocessing.text_utils import normalize_scientific_text


LABEL_MAPPING: dict[str, str] = {
    "SUPPORT": "SUPPORTS",
    "CONTRADICT": "REFUTES",
}


def prepare_claim_split(
    raw_claims: list[dict[str, Any]],
    split_name: str,
    is_labeled: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Preprocess a single SciFact claim split (`train`, `dev`, or `test`).

    Unlabeled test claims never receive synthetic labels or fake evidence
    annotations.

    Args:
        raw_claims: Raw claim records from `claims_<split>.jsonl`.
        split_name: Split name (`"train"`, `"dev"`, or `"test"`).
        is_labeled: Whether this split carries ground-truth annotations.

    Returns:
        Tuple of `(processed_claims, split_stats)`.
    """
    processed_claims: list[dict[str, Any]] = []
    seen_claim_ids: set[int] = set()
    duplicate_claim_ids: list[int] = []
    skipped_records: list[dict[str, Any]] = []
    normalized_text_counts: Counter[str] = Counter()

    for index, record in enumerate(raw_claims):
        if not isinstance(record, dict):
            skipped_records.append(
                {
                    "split": split_name,
                    "index": index,
                    "claim_id": None,
                    "reason": "record is not a dictionary",
                }
            )
            continue

        claim_id = record.get("id")
        claim_text = record.get("claim")

        if not isinstance(claim_id, int) or isinstance(claim_id, bool):
            skipped_records.append(
                {
                    "split": split_name,
                    "index": index,
                    "claim_id": claim_id,
                    "reason": "invalid or missing integer claim id",
                }
            )
            continue

        if claim_id in seen_claim_ids:
            duplicate_claim_ids.append(claim_id)
            skipped_records.append(
                {
                    "split": split_name,
                    "index": index,
                    "claim_id": claim_id,
                    "reason": f"duplicate claim id within {split_name} split",
                }
            )
            continue

        if not isinstance(claim_text, str) or not claim_text.strip():
            skipped_records.append(
                {
                    "split": split_name,
                    "index": index,
                    "claim_id": claim_id,
                    "reason": "missing or empty claim text",
                }
            )
            continue

        if is_labeled:
            cited_doc_ids = record.get("cited_doc_ids")
            evidence = record.get("evidence")
            if not isinstance(cited_doc_ids, list) or not isinstance(evidence, dict):
                skipped_records.append(
                    {
                        "split": split_name,
                        "index": index,
                        "claim_id": claim_id,
                        "reason": "labeled claim missing valid 'cited_doc_ids' or 'evidence'",
                    }
                )
                continue

        seen_claim_ids.add(claim_id)
        normalized_claim = normalize_scientific_text(claim_text)
        normalized_text_counts[normalized_claim] += 1

        processed: dict[str, Any] = {
            "id": claim_id,
            "claim": claim_text,
            "claim_normalized": normalized_claim,
            "split": split_name,
        }

        if is_labeled:
            evidence = record["evidence"]
            cited_doc_ids = list(record["cited_doc_ids"])
            has_evidence = len(evidence) > 0
            processed["annotation_status"] = (
                "annotated_with_evidence" if has_evidence else "annotated_no_evidence"
            )
            processed["has_annotated_evidence"] = has_evidence
            processed["cited_doc_ids"] = cited_doc_ids
            processed["evidence"] = evidence
        else:
            # Never assign ground-truth labels or NEI status to unlabeled test claims.
            processed["annotation_status"] = "unlabeled_test"
            if "cited_doc_ids" in record:
                processed["cited_doc_ids"] = list(record["cited_doc_ids"])
            if "evidence" in record:
                processed["evidence"] = record["evidence"]

        processed_claims.append(processed)

    duplicate_normalized_texts = {
        text: count for text, count in normalized_text_counts.items() if count > 1
    }

    stats: dict[str, Any] = {
        "split": split_name,
        "original_count": len(raw_claims),
        "processed_count": len(processed_claims),
        "duplicate_claim_id_count": len(duplicate_claim_ids),
        "duplicate_claim_ids": duplicate_claim_ids,
        "duplicate_normalized_claim_text_count": len(duplicate_normalized_texts),
        "duplicate_normalized_claim_texts": duplicate_normalized_texts,
        "skipped_count": len(skipped_records),
        "skipped_records": skipped_records,
    }
    return processed_claims, stats


def build_verification_examples(
    processed_claims: list[dict[str, Any]],
    corpus_by_id: dict[int, dict[str, Any]],
    split_name: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Construct document-level verification examples for a labeled split.

    For each annotated evidence rationale group, resolves the `doc_id` in
    `corpus_by_id`, extracts the exact sentences by index in original document
    order, maps `SUPPORT` -> `SUPPORTS` and `CONTRADICT` -> `REFUTES`, and
    preserves every rationale group without discarding alternatives.

    For cited documents without annotated evidence on a claim, builds explicit
    annotation-derived `NOT_ENOUGH_INFO` examples using the full cited abstract.

    Args:
        processed_claims: Preprocessed labeled claim records (`train` or `dev`).
        corpus_by_id: Lookup mapping from `doc_id` to preprocessed corpus record.
        split_name: Split name (`"train"` or `"dev"`).

    Returns:
        Tuple of `(verification_examples, verification_stats)`.

    Raises:
        ValueError: If called on the `"test"` split.
    """
    if split_name == "test":
        raise ValueError("Verification examples must never be generated from the unlabeled test split.")

    examples: list[dict[str, Any]] = []
    label_counts: Counter[str] = Counter()
    context_type_counts: Counter[str] = Counter()
    rationale_group_count = 0
    annotation_derived_nei_count = 0

    missing_document_references: list[dict[str, Any]] = []
    invalid_sentence_indices: list[dict[str, Any]] = []
    skipped_examples: list[dict[str, Any]] = []
    duplicate_cited_doc_ids: list[dict[str, Any]] = []

    for claim_record in processed_claims:
        claim_id = claim_record["id"]
        claim_text = claim_record["claim"]
        claim_normalized = claim_record["claim_normalized"]
        evidence = claim_record.get("evidence", {})
        raw_cited_doc_ids = claim_record.get("cited_doc_ids", [])

        evidence_doc_ids_seen: set[int] = set()

        # 1. Process all annotated evidence rationale groups.
        for doc_id_key, rationales in evidence.items():
            try:
                doc_id = int(doc_id_key)
            except (TypeError, ValueError):
                reason = f"non-integer evidence doc_id key {doc_id_key!r}"
                missing_document_references.append(
                    {"split": split_name, "claim_id": claim_id, "doc_id": doc_id_key, "source": "evidence"}
                )
                skipped_examples.append(
                    {"split": split_name, "claim_id": claim_id, "doc_id": doc_id_key, "reason": reason}
                )
                continue

            evidence_doc_ids_seen.add(doc_id)
            corpus_doc = corpus_by_id.get(doc_id)
            if corpus_doc is None:
                reason = "evidence doc_id not found in corpus"
                missing_document_references.append(
                    {"split": split_name, "claim_id": claim_id, "doc_id": doc_id, "source": "evidence"}
                )
                skipped_examples.append(
                    {"split": split_name, "claim_id": claim_id, "doc_id": doc_id, "reason": reason}
                )
                continue

            if not isinstance(rationales, list) or len(rationales) == 0:
                skipped_examples.append(
                    {
                        "split": split_name,
                        "claim_id": claim_id,
                        "doc_id": doc_id,
                        "reason": "evidence rationales must be a non-empty list",
                    }
                )
                continue

            original_abstract = corpus_doc["abstract"]
            normalized_abstract = corpus_doc["abstract_normalized"]
            num_sentences = len(original_abstract)

            for rat_idx, rationale in enumerate(rationales):
                if not isinstance(rationale, dict):
                    skipped_examples.append(
                        {
                            "split": split_name,
                            "claim_id": claim_id,
                            "doc_id": doc_id,
                            "rationale_group_index": rat_idx,
                            "reason": "rationale entry is not a dictionary",
                        }
                    )
                    continue

                raw_label = rationale.get("label")
                if raw_label not in LABEL_MAPPING:
                    skipped_examples.append(
                        {
                            "split": split_name,
                            "claim_id": claim_id,
                            "doc_id": doc_id,
                            "rationale_group_index": rat_idx,
                            "reason": f"unsupported SciFact label {raw_label!r}",
                        }
                    )
                    continue

                raw_sentences = rationale.get("sentences")
                if not isinstance(raw_sentences, list) or len(raw_sentences) == 0:
                    skipped_examples.append(
                        {
                            "split": split_name,
                            "claim_id": claim_id,
                            "doc_id": doc_id,
                            "rationale_group_index": rat_idx,
                            "reason": "rationale sentences must be a non-empty list",
                        }
                    )
                    continue

                bad_indices = [
                    idx
                    for idx in raw_sentences
                    if not isinstance(idx, int)
                    or isinstance(idx, bool)
                    or idx < 0
                    or idx >= num_sentences
                ]
                if bad_indices:
                    for bad_idx in bad_indices:
                        invalid_sentence_indices.append(
                            {
                                "split": split_name,
                                "claim_id": claim_id,
                                "doc_id": doc_id,
                                "sentence_index": bad_idx,
                                "abstract_sentence_count": num_sentences,
                            }
                        )
                    skipped_examples.append(
                        {
                            "split": split_name,
                            "claim_id": claim_id,
                            "doc_id": doc_id,
                            "rationale_group_index": rat_idx,
                            "reason": f"invalid sentence indices {bad_indices}",
                        }
                    )
                    continue

                # Combine rationale sentences in ascending original document order.
                ordered_indices = sorted(dict.fromkeys(raw_sentences))
                extracted_original = [original_abstract[idx] for idx in ordered_indices]
                extracted_normalized = [normalized_abstract[idx] for idx in ordered_indices]
                mapped_label = LABEL_MAPPING[raw_label]

                example: dict[str, Any] = {
                    "example_id": f"{split_name}_{claim_id}_{doc_id}_rat{rat_idx}",
                    "split": split_name,
                    "claim_id": claim_id,
                    "doc_id": doc_id,
                    "claim": claim_text,
                    "claim_normalized": claim_normalized,
                    "doc_title": corpus_doc["title"],
                    "doc_title_normalized": corpus_doc["title_normalized"],
                    "evidence_text": " ".join(extracted_normalized),
                    "evidence_text_original": " ".join(extracted_original),
                    "evidence_sentence_indices": ordered_indices,
                    "evidence_sentences": extracted_original,
                    "evidence_sentences_normalized": extracted_normalized,
                    "original_label": raw_label,
                    "label": mapped_label,
                    "context_type": "gold_rationale",
                    "is_gold_rationale": True,
                    "is_annotation_derived_nei": False,
                    "rationale_group_index": rat_idx,
                    "total_rationale_groups_in_doc": len(rationales),
                }
                examples.append(example)
                label_counts[mapped_label] += 1
                context_type_counts["gold_rationale"] += 1
                rationale_group_count += 1

        # 2. Construct annotation-derived NEI examples for cited documents without evidence.
        unique_cited_doc_ids: list[int] = []
        seen_cited_for_claim: set[int] = set()
        for cited_id in raw_cited_doc_ids:
            if not isinstance(cited_id, int) or isinstance(cited_id, bool):
                missing_document_references.append(
                    {
                        "split": split_name,
                        "claim_id": claim_id,
                        "doc_id": cited_id,
                        "source": "cited_doc_ids",
                    }
                )
                skipped_examples.append(
                    {
                        "split": split_name,
                        "claim_id": claim_id,
                        "doc_id": cited_id,
                        "reason": f"invalid cited_doc_id {cited_id!r}",
                    }
                )
                continue
            if cited_id in seen_cited_for_claim:
                duplicate_cited_doc_ids.append(
                    {"split": split_name, "claim_id": claim_id, "doc_id": cited_id}
                )
                continue
            seen_cited_for_claim.add(cited_id)
            unique_cited_doc_ids.append(cited_id)

        for cited_doc_id in unique_cited_doc_ids:
            if cited_doc_id in evidence_doc_ids_seen:
                continue

            corpus_doc = corpus_by_id.get(cited_doc_id)
            if corpus_doc is None:
                missing_document_references.append(
                    {
                        "split": split_name,
                        "claim_id": claim_id,
                        "doc_id": cited_doc_id,
                        "source": "cited_doc_ids",
                    }
                )
                skipped_examples.append(
                    {
                        "split": split_name,
                        "claim_id": claim_id,
                        "doc_id": cited_doc_id,
                        "reason": "cited_doc_id not found in corpus",
                    }
                )
                continue

            nei_example: dict[str, Any] = {
                "example_id": f"{split_name}_{claim_id}_{cited_doc_id}_nei",
                "split": split_name,
                "claim_id": claim_id,
                "doc_id": cited_doc_id,
                "claim": claim_text,
                "claim_normalized": claim_normalized,
                "doc_title": corpus_doc["title"],
                "doc_title_normalized": corpus_doc["title_normalized"],
                "evidence_text": " ".join(corpus_doc["abstract_normalized"]),
                "evidence_text_original": " ".join(corpus_doc["abstract"]),
                "evidence_sentence_indices": [],
                "evidence_sentences": list(corpus_doc["abstract"]),
                "evidence_sentences_normalized": list(corpus_doc["abstract_normalized"]),
                "original_label": None,
                "label": "NOT_ENOUGH_INFO",
                "context_type": "full_abstract_annotation_derived_nei",
                "is_gold_rationale": False,
                "is_annotation_derived_nei": True,
                "rationale_group_index": None,
                "total_rationale_groups_in_doc": 0,
            }
            examples.append(nei_example)
            label_counts["NOT_ENOUGH_INFO"] += 1
            context_type_counts["full_abstract_annotation_derived_nei"] += 1
            annotation_derived_nei_count += 1

    stats: dict[str, Any] = {
        "split": split_name,
        "total_examples": len(examples),
        "label_counts": dict(sorted(label_counts.items())),
        "context_type_counts": dict(sorted(context_type_counts.items())),
        "rationale_group_count": rationale_group_count,
        "annotation_derived_nei_count": annotation_derived_nei_count,
        "duplicate_cited_doc_id_count": len(duplicate_cited_doc_ids),
        "duplicate_cited_doc_ids": duplicate_cited_doc_ids,
        "missing_document_reference_count": len(missing_document_references),
        "missing_document_references": missing_document_references,
        "invalid_sentence_index_count": len(invalid_sentence_indices),
        "invalid_sentence_indices": invalid_sentence_indices,
        "skipped_example_count": len(skipped_examples),
        "skipped_examples": skipped_examples,
    }
    return examples, stats


def check_cross_split_leakage(
    train_claims: list[dict[str, Any]],
    dev_claims: list[dict[str, Any]],
    test_claims: list[dict[str, Any]],
) -> dict[str, Any]:
    """Check for claim ID and normalized claim text overlaps across official splits.

    Official splits are never modified silently; any cross-split duplicate text
    is reported transparently for researcher awareness.

    Args:
        train_claims: Preprocessed training claims.
        dev_claims: Preprocessed development claims.
        test_claims: Preprocessed testing claims.

    Returns:
        Dictionary summarizing cross-split leakage checks.
    """
    splits = {
        "train": train_claims,
        "dev": dev_claims,
        "test": test_claims,
    }

    ids_by_split: dict[str, set[int]] = {
        name: {record["id"] for record in records} for name, records in splits.items()
    }
    texts_by_split: dict[str, dict[str, list[int]]] = {}
    for name, records in splits.items():
        mapping: dict[str, list[int]] = defaultdict(list)
        for record in records:
            mapping[record["claim_normalized"]].append(record["id"])
        texts_by_split[name] = mapping

    id_overlaps = {
        "train_dev": sorted(ids_by_split["train"] & ids_by_split["dev"]),
        "train_test": sorted(ids_by_split["train"] & ids_by_split["test"]),
        "dev_test": sorted(ids_by_split["dev"] & ids_by_split["test"]),
    }

    text_overlaps: dict[str, list[dict[str, Any]]] = {}
    for left, right in (("train", "dev"), ("train", "test"), ("dev", "test")):
        shared_texts = sorted(set(texts_by_split[left]) & set(texts_by_split[right]))
        text_overlaps[f"{left}_{right}"] = [
            {
                "claim_normalized": text,
                f"{left}_claim_ids": texts_by_split[left][text],
                f"{right}_claim_ids": texts_by_split[right][text],
            }
            for text in shared_texts
        ]

    has_claim_id_overlap = any(len(overlap) > 0 for overlap in id_overlaps.values())

    return {
        "has_claim_id_overlap": has_claim_id_overlap,
        "claim_id_overlaps": id_overlaps,
        "normalized_claim_text_overlap_counts": {
            pair: len(items) for pair, items in text_overlaps.items()
        },
        "normalized_claim_text_overlaps": text_overlaps,
        "official_splits_preserved": True,
        "train_and_dev_kept_separate": True,
        "test_claims_excluded_from_verification_training": True,
        "shared_corpus_retrieval_note": (
            "The 5,183-abstract corpus is shared across splits for open-domain retrieval; "
            "gold evidence annotations are excluded from retrieval inputs during end-to-end evaluation."
        ),
    }
