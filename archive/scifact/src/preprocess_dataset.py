"""End-to-end SciFact Data Preprocessing Pipeline (Phase 3).

Reads the raw SciFact dataset from `data/raw/data/` (or `data/raw/`), applies
conservative scientific text normalization, preserves official splits, builds
document-level verification examples for `train` and `dev`, checks for data
leakage, and writes processed outputs plus `preprocessing_summary.json` to
`data/processed/`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.explore_dataset import (
    get_project_root,
    load_jsonl,
    resolve_scifact_data_dir,
    verify_dataset_files,
)
from src.preprocessing.prepare_claims import (
    LABEL_MAPPING,
    build_verification_examples,
    check_cross_split_leakage,
    prepare_claim_split,
)
from src.preprocessing.prepare_corpus import prepare_corpus_records
from src.preprocessing.text_utils import write_json, write_jsonl


def run_preprocessing(
    data_dir: Path | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute the complete Phase 3 SciFact preprocessing pipeline.

    Args:
        data_dir: Optional directory containing the raw SciFact JSONL files.
            Defaults to resolving `data/raw/data` or `data/raw` from project root.
        output_dir: Optional directory for processed outputs. Defaults to
            `<project_root>/data/processed`.

    Returns:
        Summary metadata dictionary matching `preprocessing_summary.json`.
    """
    project_root = get_project_root()
    resolved_data_dir = data_dir if data_dir is not None else resolve_scifact_data_dir(project_root)
    resolved_output_dir = output_dir if output_dir is not None else project_root / "data" / "processed"
    resolved_output_dir.mkdir(parents=True, exist_ok=True)

    verified_files = verify_dataset_files(resolved_data_dir)

    parse_errors: list[str] = []
    raw_corpus = load_jsonl(verified_files["corpus.jsonl"], parse_errors=parse_errors)
    raw_train = load_jsonl(verified_files["claims_train.jsonl"], parse_errors=parse_errors)
    raw_dev = load_jsonl(verified_files["claims_dev.jsonl"], parse_errors=parse_errors)
    raw_test = load_jsonl(verified_files["claims_test.jsonl"], parse_errors=parse_errors)

    # 1. Preprocess scientific abstracts corpus.
    processed_corpus, corpus_by_id, corpus_stats = prepare_corpus_records(raw_corpus)

    # 2. Preprocess train, dev, and test claim splits independently.
    processed_train, train_claim_stats = prepare_claim_split(raw_train, "train", is_labeled=True)
    processed_dev, dev_claim_stats = prepare_claim_split(raw_dev, "dev", is_labeled=True)
    processed_test, test_claim_stats = prepare_claim_split(raw_test, "test", is_labeled=False)

    # 3. Build document-level verification examples for labeled splits only.
    verification_train, verification_train_stats = build_verification_examples(
        processed_train, corpus_by_id, split_name="train"
    )
    verification_dev, verification_dev_stats = build_verification_examples(
        processed_dev, corpus_by_id, split_name="dev"
    )

    # 4. Run cross-split data leakage checks.
    leakage_checks = check_cross_split_leakage(
        processed_train, processed_dev, processed_test
    )

    # 5. Write deterministic JSONL outputs.
    output_paths = {
        "corpus": resolved_output_dir / "corpus.jsonl",
        "claims_train": resolved_output_dir / "claims_train.jsonl",
        "claims_dev": resolved_output_dir / "claims_dev.jsonl",
        "claims_test": resolved_output_dir / "claims_test.jsonl",
        "verification_train": resolved_output_dir / "verification_train.jsonl",
        "verification_dev": resolved_output_dir / "verification_dev.jsonl",
        "preprocessing_summary": resolved_output_dir / "preprocessing_summary.json",
    }

    written_counts = {
        "corpus": write_jsonl(processed_corpus, output_paths["corpus"]),
        "claims_train": write_jsonl(processed_train, output_paths["claims_train"]),
        "claims_dev": write_jsonl(processed_dev, output_paths["claims_dev"]),
        "claims_test": write_jsonl(processed_test, output_paths["claims_test"]),
        "verification_train": write_jsonl(verification_train, output_paths["verification_train"]),
        "verification_dev": write_jsonl(verification_dev, output_paths["verification_dev"]),
    }

    # 6. Assemble and write preprocessing metadata summary.
    all_missing_doc_refs = (
        verification_train_stats["missing_document_references"]
        + verification_dev_stats["missing_document_references"]
    )
    all_invalid_sentence_indices = (
        verification_train_stats["invalid_sentence_indices"]
        + verification_dev_stats["invalid_sentence_indices"]
    )
    all_skipped_items = (
        corpus_stats["skipped_records"]
        + train_claim_stats["skipped_records"]
        + dev_claim_stats["skipped_records"]
        + test_claim_stats["skipped_records"]
        + verification_train_stats["skipped_examples"]
        + verification_dev_stats["skipped_examples"]
    )

    summary: dict[str, Any] = {
        "original_and_processed_record_counts": {
            "corpus": {
                "original": corpus_stats["original_count"],
                "processed": written_counts["corpus"],
            },
            "claims_train": {
                "original": train_claim_stats["original_count"],
                "processed": written_counts["claims_train"],
            },
            "claims_dev": {
                "original": dev_claim_stats["original_count"],
                "processed": written_counts["claims_dev"],
            },
            "claims_test": {
                "original": test_claim_stats["original_count"],
                "processed": written_counts["claims_test"],
            },
            "verification_train": {
                "processed": written_counts["verification_train"],
            },
            "verification_dev": {
                "processed": written_counts["verification_dev"],
            },
        },
        "verification_example_counts_by_split_and_label": {
            "train": {
                "total": verification_train_stats["total_examples"],
                "by_label": verification_train_stats["label_counts"],
                "by_context_type": verification_train_stats["context_type_counts"],
            },
            "dev": {
                "total": verification_dev_stats["total_examples"],
                "by_label": verification_dev_stats["label_counts"],
                "by_context_type": verification_dev_stats["context_type_counts"],
            },
        },
        "rationale_group_counts": {
            "train": verification_train_stats["rationale_group_count"],
            "dev": verification_dev_stats["rationale_group_count"],
            "total": (
                verification_train_stats["rationale_group_count"]
                + verification_dev_stats["rationale_group_count"]
            ),
        },
        "annotation_derived_nei_counts": {
            "train": verification_train_stats["annotation_derived_nei_count"],
            "dev": verification_dev_stats["annotation_derived_nei_count"],
            "total": (
                verification_train_stats["annotation_derived_nei_count"]
                + verification_dev_stats["annotation_derived_nei_count"]
            ),
        },
        "duplicate_record_statistics": {
            "corpus_duplicate_doc_ids": corpus_stats["duplicate_doc_id_count"],
            "train_duplicate_claim_ids": train_claim_stats["duplicate_claim_id_count"],
            "dev_duplicate_claim_ids": dev_claim_stats["duplicate_claim_id_count"],
            "test_duplicate_claim_ids": test_claim_stats["duplicate_claim_id_count"],
            "train_duplicate_cited_doc_ids_deduped": verification_train_stats[
                "duplicate_cited_doc_id_count"
            ],
            "dev_duplicate_cited_doc_ids_deduped": verification_dev_stats[
                "duplicate_cited_doc_id_count"
            ],
            "duplicate_cited_doc_id_details": (
                verification_train_stats["duplicate_cited_doc_ids"]
                + verification_dev_stats["duplicate_cited_doc_ids"]
            ),
            "within_split_duplicate_normalized_claim_texts": {
                "train": train_claim_stats["duplicate_normalized_claim_texts"],
                "dev": dev_claim_stats["duplicate_normalized_claim_texts"],
                "test": test_claim_stats["duplicate_normalized_claim_texts"],
            },
        },
        "missing_document_references": {
            "count": len(all_missing_doc_refs),
            "details": all_missing_doc_refs,
        },
        "invalid_sentence_indices": {
            "count": len(all_invalid_sentence_indices),
            "details": all_invalid_sentence_indices,
        },
        "skipped_examples_and_reasons": {
            "jsonl_parse_error_count": len(parse_errors),
            "jsonl_parse_errors": parse_errors,
            "skipped_count": len(all_skipped_items),
            "details": all_skipped_items,
        },
        "data_leakage_checks": leakage_checks,
        "output_file_paths": {
            key: str(path.relative_to(project_root))
            if path.is_relative_to(project_root)
            else str(path)
            for key, path in output_paths.items()
        },
        "preprocessing_configuration": {
            "text_normalization": {
                "strip_leading_trailing_whitespace": True,
                "collapse_repeated_whitespace": True,
                "lowercase": False,
                "stemming_or_lemmatization": False,
                "stopword_removal": False,
                "preserve_scientific_terms_units_numbers_negation": True,
                "preserve_sentence_boundaries_and_indices": True,
            },
            "label_mapping": LABEL_MAPPING,
            "preserve_all_rationale_groups": True,
            "nei_construction_strategy": (
                "Annotation-derived NOT_ENOUGH_INFO examples created from cited_doc_ids "
                "that lack annotated evidence rationales, using the full abstract as context."
            ),
            "limitations_and_evaluation_notes": {
                "annotation_derived_nei_limitation": (
                    "Annotation-derived NEI examples use full cited abstracts without gold "
                    "sentence rationales; they reflect lack of annotated support/contradiction "
                    "for cited papers rather than independently verified negative evidence "
                    "across the entire 5,183-document corpus."
                ),
                "gold_vs_end_to_end_evaluation": (
                    "Verification models evaluated on gold_rationale vs full_abstract inputs "
                    "measure oracle-context verification performance, whereas end-to-end "
                    "evaluation must retrieve candidate documents and sentences from the "
                    "corpus without using gold evidence or cited_doc_ids."
                ),
            },
        },
    }

    write_json(summary, output_paths["preprocessing_summary"])
    return summary


def print_summary(summary: dict[str, Any]) -> None:
    """Print a concise human-readable preprocessing summary."""
    counts = summary["original_and_processed_record_counts"]
    verif = summary["verification_example_counts_by_split_and_label"]
    leakage = summary["data_leakage_checks"]

    print("\n" + "=" * 72)
    print("PHASE 3 PREPROCESSING COMPLETE")
    print("=" * 72)
    print("Record counts (original -> processed):")
    for key in ("corpus", "claims_train", "claims_dev", "claims_test"):
        print(f"  - {key:<14}: {counts[key]['original']} -> {counts[key]['processed']}")
    print(f"  - verification_train : {counts['verification_train']['processed']}")
    print(f"  - verification_dev   : {counts['verification_dev']['processed']}")

    print("\nVerification examples by split and label:")
    for split in ("train", "dev"):
        print(f"  [{split.upper()}] total={verif[split]['total']} -> {verif[split]['by_label']}")

    print("\nIntegrity & leakage checks:")
    print(f"  - Missing document references : {summary['missing_document_references']['count']}")
    print(f"  - Invalid sentence indices    : {summary['invalid_sentence_indices']['count']}")
    print(f"  - Skipped items               : {summary['skipped_examples_and_reasons']['skipped_count']}")
    print(f"  - Cross-split ID overlaps     : {leakage['claim_id_overlaps']}")
    print(
        "  - Cross-split text overlaps   : "
        f"{leakage['normalized_claim_text_overlap_counts']}"
    )


def main() -> None:
    """Run the SciFact preprocessing pipeline and print summary."""
    summary = run_preprocessing()
    print_summary(summary)


if __name__ == "__main__":
    main()
