"""SciFact Dataset Exploration and Validation Script (Phase 2).

This module loads, inspects, summarizes, and validates the raw SciFact dataset
files (`corpus.jsonl`, `claims_train.jsonl`, `claims_dev.jsonl`, and
`claims_test.jsonl`) using Python's standard library.

It resolves all file paths relative to the project root using `pathlib.Path`,
so it works reliably regardless of the current working directory.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any


REQUIRED_DATASET_FILES: tuple[str, ...] = (
    "corpus.jsonl",
    "claims_train.jsonl",
    "claims_dev.jsonl",
    "claims_test.jsonl",
)


def get_project_root() -> Path:
    """Return the project root directory regardless of the working directory."""
    return Path(__file__).resolve().parent.parent


def resolve_scifact_data_dir(project_root: Path) -> Path:
    """Locate the directory containing the extracted SciFact JSONL files.

    Checks `data/raw/data` first (the default layout produced by extracting
    `scifact.tar.gz`) and falls back to `data/raw`.

    Args:
        project_root: Absolute path to the repository root.

    Returns:
        Path to the directory containing the required SciFact JSONL files.

    Raises:
        FileNotFoundError: If none of the candidate directories contain all
            required dataset files.
    """
    raw_root = project_root / "data" / "raw"
    candidates = [raw_root / "data", raw_root]

    for candidate in candidates:
        if all((candidate / filename).is_file() for filename in REQUIRED_DATASET_FILES):
            return candidate

    checked_paths = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        f"Could not locate all required SciFact files ({', '.join(REQUIRED_DATASET_FILES)}). "
        f"Checked directories: {checked_paths}"
    )


def verify_dataset_files(
    data_dir: Path,
    required_files: tuple[str, ...] = REQUIRED_DATASET_FILES,
) -> dict[str, Path]:
    """Verify that every required dataset file exists and is non-empty.

    Args:
        data_dir: Directory where the dataset files live.
        required_files: Filenames that must be present.

    Returns:
        Mapping from filename to its resolved `Path`.

    Raises:
        FileNotFoundError: If a required file does not exist.
        ValueError: If a required file is empty.
    """
    verified_paths: dict[str, Path] = {}
    for filename in required_files:
        file_path = data_dir / filename
        if not file_path.is_file():
            raise FileNotFoundError(f"Missing required dataset file: {file_path}")
        if file_path.stat().st_size == 0:
            raise ValueError(f"Dataset file is empty: {file_path}")
        verified_paths[filename] = file_path
    return verified_paths


def load_jsonl(
    file_path: Path,
    parse_errors: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Load a JSON Lines (`.jsonl`) file into a list of dictionaries.

    Each non-empty line in a `.jsonl` file must be a valid JSON object.

    Args:
        file_path: Path to the `.jsonl` file.
        parse_errors: Optional list to collect malformed line descriptions
            instead of raising an exception immediately.

    Returns:
        List of parsed JSON dictionary records.

    Raises:
        FileNotFoundError: If `file_path` does not exist.
        ValueError: If `parse_errors` is `None` and a malformed line is found.
    """
    if not file_path.is_file():
        raise FileNotFoundError(f"JSONL file not found: {file_path}")

    records: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                # Skip blank lines, if any, without failing.
                continue

            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                message = f"{file_path.name} line {line_number}: invalid JSON ({exc.msg})"
                if parse_errors is not None:
                    parse_errors.append(message)
                    continue
                raise ValueError(message) from exc

            if not isinstance(parsed, dict):
                message = (
                    f"{file_path.name} line {line_number}: expected JSON object (dict), "
                    f"got {type(parsed).__name__}"
                )
                if parse_errors is not None:
                    parse_errors.append(message)
                    continue
                raise ValueError(message)

            records.append(parsed)

    return records


def describe_value_type(value: Any) -> str:
    """Return a readable Python type description for a JSON field value."""
    if isinstance(value, list):
        if not value:
            return "list (empty)"
        element_types = sorted({type(item).__name__ for item in value})
        return f"list[{' | '.join(element_types)}]"
    return type(value).__name__


def inspect_field_types(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Inspect field names, observed Python types, and presence counts.

    Args:
        records: List of parsed dictionary records.

    Returns:
        Mapping from field name to its record presence count and observed types.
    """
    type_map: dict[str, set[str]] = defaultdict(set)
    presence_counts: Counter[str] = Counter()

    for record in records:
        for field_name, value in record.items():
            presence_counts[field_name] += 1
            type_map[field_name].add(describe_value_type(value))

    return {
        field_name: {
            "count": presence_counts[field_name],
            "types": sorted(type_map[field_name]),
        }
        for field_name in presence_counts
    }


def summarize_labeled_split(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize evidence annotations and label distributions for a labeled split.

    Note: In SciFact, a single claim may cite multiple documents in `evidence`,
    and each document may contain multiple rationale dictionaries
    (`{"sentences": [...], "label": "..."}`). Therefore, both rationale-level
    and claim-level distributions are computed.

    Args:
        records: Labeled claim records (train or dev).

    Returns:
        Dictionary of split summary counts and label distributions.
    """
    rationale_label_counts: Counter[str] = Counter()
    claim_category_counts: Counter[str] = Counter()
    claims_with_evidence = 0
    claims_without_evidence = 0
    claims_with_multiple_rationales = 0
    claims_with_multiple_evidence_docs = 0

    for record in records:
        evidence = record.get("evidence")
        if not isinstance(evidence, dict) or len(evidence) == 0:
            claims_without_evidence += 1
            claim_category_counts["NO_EVIDENCE_ANNOTATED"] += 1
            continue

        claims_with_evidence += 1
        if len(evidence) > 1:
            claims_with_multiple_evidence_docs += 1

        claim_labels: set[str] = set()
        rationale_count_for_claim = 0

        for rationales in evidence.values():
            if not isinstance(rationales, list):
                continue
            rationale_count_for_claim += len(rationales)
            for rationale in rationales:
                if isinstance(rationale, dict) and isinstance(rationale.get("label"), str):
                    label = rationale["label"]
                    rationale_label_counts[label] += 1
                    claim_labels.add(label)

        if rationale_count_for_claim > 1:
            claims_with_multiple_rationales += 1

        if len(claim_labels) == 1:
            only_label = next(iter(claim_labels))
            claim_category_counts[only_label] += 1
        elif len(claim_labels) > 1:
            joined = "+".join(sorted(claim_labels))
            claim_category_counts[f"MIXED({joined})"] += 1
        else:
            claim_category_counts["MALFORMED_EVIDENCE"] += 1

    return {
        "total_claims": len(records),
        "claims_with_evidence": claims_with_evidence,
        "claims_without_evidence": claims_without_evidence,
        "claims_with_multiple_evidence_docs": claims_with_multiple_evidence_docs,
        "claims_with_multiple_rationales": claims_with_multiple_rationales,
        "rationale_label_counts": dict(rationale_label_counts),
        "claim_category_counts": dict(claim_category_counts),
    }


def validate_corpus_records(
    corpus_records: list[dict[str, Any]],
) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    """Validate corpus records and build a lookup index by `doc_id`.

    Args:
        corpus_records: Parsed records from `corpus.jsonl`.

    Returns:
        Tuple of `(corpus_by_id, validation_report)`.
    """
    corpus_by_id: dict[int, dict[str, Any]] = {}
    errors: list[str] = []
    duplicate_doc_ids = 0
    malformed_records = 0

    required_fields = ("doc_id", "title", "abstract", "structured")

    for index, record in enumerate(corpus_records):
        record_errors: list[str] = []

        for field in required_fields:
            if field not in record:
                record_errors.append(f"corpus record #{index}: missing '{field}'")

        doc_id = record.get("doc_id")
        title = record.get("title")
        abstract = record.get("abstract")
        structured = record.get("structured")

        if not isinstance(doc_id, int) or isinstance(doc_id, bool):
            record_errors.append(f"corpus record #{index}: invalid doc_id {doc_id!r}")
        if not isinstance(title, str) or not title.strip():
            record_errors.append(f"corpus record #{index} (doc_id={doc_id}): empty or non-str title")
        if (
            not isinstance(abstract, list)
            or len(abstract) == 0
            or not all(isinstance(sent, str) and sent.strip() for sent in abstract)
        ):
            record_errors.append(
                f"corpus record #{index} (doc_id={doc_id}): invalid or empty abstract sentence list"
            )
        if not isinstance(structured, bool):
            record_errors.append(
                f"corpus record #{index} (doc_id={doc_id}): 'structured' must be bool"
            )

        if record_errors:
            malformed_records += 1
            errors.extend(record_errors)
            continue

        if doc_id in corpus_by_id:
            duplicate_doc_ids += 1
            errors.append(f"Duplicate doc_id in corpus: {doc_id}")
        else:
            corpus_by_id[doc_id] = record

    report = {
        "total_records": len(corpus_records),
        "unique_valid_docs": len(corpus_by_id),
        "duplicate_doc_ids": duplicate_doc_ids,
        "malformed_records": malformed_records,
        "errors": errors,
    }
    return corpus_by_id, report


def validate_claim_records(
    claim_records: list[dict[str, Any]],
    split_name: str,
    corpus_by_id: dict[int, dict[str, Any]],
    is_labeled: bool,
) -> dict[str, Any]:
    """Validate claim schema, corpus document references, and sentence indices.

    Args:
        claim_records: Parsed records from a claim split.
        split_name: Human-readable split name (e.g., `"train"`, `"dev"`, `"test"`).
        corpus_by_id: Validated mapping from `doc_id` to corpus record.
        is_labeled: Whether the split is expected to include `evidence` and
            `cited_doc_ids`.

    Returns:
        Validation summary dictionary for the split.
    """
    seen_claim_ids: set[int] = set()
    duplicate_claim_ids = 0
    malformed_records = 0
    errors: list[str] = []

    cited_doc_refs_checked = 0
    valid_cited_doc_refs = 0
    missing_cited_doc_refs = 0

    evidence_doc_refs_checked = 0
    valid_evidence_doc_refs = 0
    missing_evidence_doc_refs = 0

    sentence_indices_checked = 0
    valid_sentence_indices = 0
    invalid_sentence_indices = 0

    observed_labels: Counter[str] = Counter()
    valid_labels = {"SUPPORT", "CONTRADICT"}

    for index, record in enumerate(claim_records):
        record_has_error = False
        claim_id = record.get("id")
        claim_text = record.get("claim")

        if not isinstance(claim_id, int) or isinstance(claim_id, bool):
            record_has_error = True
            errors.append(f"{split_name} record #{index}: invalid id {claim_id!r}")
        elif claim_id in seen_claim_ids:
            duplicate_claim_ids += 1
            errors.append(f"{split_name}: duplicate claim id {claim_id}")
        else:
            seen_claim_ids.add(claim_id)

        if not isinstance(claim_text, str) or not claim_text.strip():
            record_has_error = True
            errors.append(f"{split_name} id={claim_id}: empty or non-str 'claim'")

        if not is_labeled:
            if record_has_error:
                malformed_records += 1
            continue

        if "cited_doc_ids" not in record or not isinstance(record["cited_doc_ids"], list):
            record_has_error = True
            errors.append(f"{split_name} id={claim_id}: missing or invalid 'cited_doc_ids'")
        else:
            for cited_id in record["cited_doc_ids"]:
                cited_doc_refs_checked += 1
                if isinstance(cited_id, int) and not isinstance(cited_id, bool) and cited_id in corpus_by_id:
                    valid_cited_doc_refs += 1
                else:
                    missing_cited_doc_refs += 1
                    record_has_error = True
                    errors.append(
                        f"{split_name} id={claim_id}: cited_doc_id {cited_id!r} not found in corpus"
                    )

        evidence = record.get("evidence")
        if "evidence" not in record or not isinstance(evidence, dict):
            record_has_error = True
            errors.append(f"{split_name} id={claim_id}: missing or invalid 'evidence'")
            if record_has_error:
                malformed_records += 1
            continue

        for doc_id_key, rationales in evidence.items():
            evidence_doc_refs_checked += 1
            try:
                doc_id = int(doc_id_key)
            except (TypeError, ValueError):
                missing_evidence_doc_refs += 1
                record_has_error = True
                errors.append(
                    f"{split_name} id={claim_id}: non-integer evidence doc_id key {doc_id_key!r}"
                )
                continue

            if doc_id not in corpus_by_id:
                missing_evidence_doc_refs += 1
                record_has_error = True
                errors.append(
                    f"{split_name} id={claim_id}: evidence doc_id {doc_id} not found in corpus"
                )
                continue

            valid_evidence_doc_refs += 1
            abstract_sentences = corpus_by_id[doc_id]["abstract"]
            num_sentences = len(abstract_sentences)

            if not isinstance(rationales, list) or len(rationales) == 0:
                record_has_error = True
                errors.append(
                    f"{split_name} id={claim_id} doc={doc_id}: rationales must be a non-empty list"
                )
                continue

            for rationale in rationales:
                if not isinstance(rationale, dict):
                    record_has_error = True
                    errors.append(
                        f"{split_name} id={claim_id} doc={doc_id}: rationale is not a dict"
                    )
                    continue

                label = rationale.get("label")
                sentences = rationale.get("sentences")

                if not isinstance(label, str) or label not in valid_labels:
                    record_has_error = True
                    errors.append(
                        f"{split_name} id={claim_id} doc={doc_id}: unexpected label {label!r}"
                    )
                else:
                    observed_labels[label] += 1

                if not isinstance(sentences, list) or len(sentences) == 0:
                    record_has_error = True
                    errors.append(
                        f"{split_name} id={claim_id} doc={doc_id}: 'sentences' must be a non-empty list"
                    )
                    continue

                for sent_idx in sentences:
                    sentence_indices_checked += 1
                    if (
                        isinstance(sent_idx, int)
                        and not isinstance(sent_idx, bool)
                        and 0 <= sent_idx < num_sentences
                    ):
                        valid_sentence_indices += 1
                    else:
                        invalid_sentence_indices += 1
                        record_has_error = True
                        errors.append(
                            f"{split_name} id={claim_id} doc={doc_id}: sentence index {sent_idx!r} "
                            f"out of range [0, {num_sentences - 1}]"
                        )

        if record_has_error:
            malformed_records += 1

    return {
        "split": split_name,
        "total_records": len(claim_records),
        "unique_claim_ids": len(seen_claim_ids),
        "duplicate_claim_ids": duplicate_claim_ids,
        "malformed_records": malformed_records,
        "cited_doc_refs_checked": cited_doc_refs_checked,
        "valid_cited_doc_refs": valid_cited_doc_refs,
        "missing_cited_doc_refs": missing_cited_doc_refs,
        "evidence_doc_refs_checked": evidence_doc_refs_checked,
        "valid_evidence_doc_refs": valid_evidence_doc_refs,
        "missing_evidence_doc_refs": missing_evidence_doc_refs,
        "sentence_indices_checked": sentence_indices_checked,
        "valid_sentence_indices": valid_sentence_indices,
        "invalid_sentence_indices": invalid_sentence_indices,
        "observed_labels": dict(observed_labels),
        "errors": errors,
    }


def print_section(title: str) -> None:
    """Print a clean, readable section header."""
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def print_field_summary(dataset_name: str, records: list[dict[str, Any]]) -> None:
    """Print field names, data types, and record presence counts."""
    field_info = inspect_field_types(records)
    total = len(records)
    print(f"\n[{dataset_name}] ({total} records)")
    for field_name, meta in field_info.items():
        types_str = ", ".join(meta["types"])
        print(f"  - {field_name}: {types_str} (present in {meta['count']}/{total} records)")


def print_samples(
    corpus: list[dict[str, Any]],
    corpus_by_id: dict[int, dict[str, Any]],
    train_claims: list[dict[str, Any]],
    test_claims: list[dict[str, Any]],
) -> None:
    """Print representative samples from the corpus and claim splits."""
    print_section("4. SAMPLE RECORDS")

    sample_doc = corpus[0]
    print("\n[Sample Research Abstract]")
    print(f"  doc_id     : {sample_doc['doc_id']}")
    print(f"  title      : {sample_doc['title']}")
    print(f"  structured : {sample_doc['structured']}")
    print(f"  sentences  : {len(sample_doc['abstract'])}")
    print(f"  sentence[0]: {sample_doc['abstract'][0]}")
    print(f"  sentence[1]: {sample_doc['abstract'][1]}")

    sample_with_evidence = next(
        (claim for claim in train_claims if claim.get("evidence")),
        None,
    )
    print("\n[Sample Claim WITH Annotated Evidence (from claims_train.jsonl)]")
    if sample_with_evidence is not None:
        print(f"  id           : {sample_with_evidence['id']}")
        print(f"  claim        : {sample_with_evidence['claim']}")
        print(f"  cited_doc_ids: {sample_with_evidence['cited_doc_ids']}")
        print(f"  evidence     : {sample_with_evidence['evidence']}")
        for doc_id_str, rationales in sample_with_evidence["evidence"].items():
            doc_id = int(doc_id_str)
            doc = corpus_by_id.get(doc_id)
            if doc is None:
                continue
            print(f"  linked doc   : [{doc_id}] {doc['title']}")
            for rationale in rationales:
                label = rationale["label"]
                for sent_idx in rationale["sentences"]:
                    print(
                        f"    -> ({label}) sentence[{sent_idx}]: {doc['abstract'][sent_idx]}"
                    )
    else:
        print("  None found.")

    sample_without_evidence = next(
        (claim for claim in train_claims if not claim.get("evidence")),
        None,
    )
    print("\n[Sample Claim WITHOUT Annotated Evidence (from claims_train.jsonl)]")
    if sample_without_evidence is not None:
        print(f"  id           : {sample_without_evidence['id']}")
        print(f"  claim        : {sample_without_evidence['claim']}")
        print(f"  cited_doc_ids: {sample_without_evidence['cited_doc_ids']}")
        print(f"  evidence     : {sample_without_evidence['evidence']}")
    else:
        print("  None found.")

    print("\n[Sample Unlabeled Test Claim (from claims_test.jsonl)]")
    sample_test = test_claims[0]
    print(f"  id           : {sample_test['id']}")
    print(f"  claim        : {sample_test['claim']}")
    print("  note         : Test claims intentionally omit 'evidence' and 'cited_doc_ids';")
    print("                 they are unlabeled evaluation inputs, NOT 'Not Enough Information'.")


def print_relationship_explanation() -> None:
    """Print an explanation of how SciFact IDs, indices, and labels connect."""
    print_section("6. RELATIONSHIP BETWEEN CLAIM IDs, DOC IDs, SENTENCES & LABELS")
    print(
        "  1. Claim ID (`id`): Uniquely identifies each scientific claim across splits.\n"
        "  2. Corpus Document ID (`doc_id` in corpus.jsonl): Uniquely identifies each\n"
        "     research paper abstract, stored as an integer.\n"
        "  3. `cited_doc_ids` (list[int]): Candidate corpus document IDs associated with\n"
        "     the claim (used in labeled splits to link claims to source papers).\n"
        "  4. `evidence` (dict[str, list[dict]]): Maps a stringified `doc_id` (e.g.,\n"
        "     '13734012') to one or more rationale objects. Each rationale object has:\n"
        "       - `sentences` (list[int]): 0-based indices into `corpus[doc_id]['abstract']`.\n"
        "       - `label` (str): Verification stance ('SUPPORT' or 'CONTRADICT') of those\n"
        "         sentences toward the claim.\n"
        "  5. Claims with `evidence == {}` in labeled splits (`train`/`dev`) have no\n"
        "     supporting or contradicting evidence annotated (typically treated as\n"
        "     NOT_ENOUGH_INFO in verification tasks). By contrast, `claims_test.jsonl`\n"
        "     omits the `evidence` field entirely because test labels are withheld."
    )


def main() -> None:
    """Run Phase 2 SciFact dataset exploration and validation."""
    project_root = get_project_root()
    data_dir = resolve_scifact_data_dir(project_root)
    verified_files = verify_dataset_files(data_dir)

    parse_errors: list[str] = []
    corpus = load_jsonl(verified_files["corpus.jsonl"], parse_errors=parse_errors)
    train_claims = load_jsonl(verified_files["claims_train.jsonl"], parse_errors=parse_errors)
    dev_claims = load_jsonl(verified_files["claims_dev.jsonl"], parse_errors=parse_errors)
    test_claims = load_jsonl(verified_files["claims_test.jsonl"], parse_errors=parse_errors)

    print_section("1. VERIFIED DATASET FILES")
    print(f"Project root : {project_root}")
    print(f"Dataset dir  : {data_dir}")
    for filename, file_path in verified_files.items():
        size_kb = file_path.stat().st_size / 1024
        print(f"  - {filename:<18} -> {file_path} ({size_kb:,.1f} KB)")

    print_section("2. DATASET COUNTS")
    print(f"  Total scientific research abstracts (corpus) : {len(corpus):,}")
    print(f"  Training claims (claims_train.jsonl)         : {len(train_claims):,}")
    print(f"  Development claims (claims_dev.jsonl)        : {len(dev_claims):,}")
    print(f"  Testing claims (claims_test.jsonl)           : {len(test_claims):,}")
    total_claims = len(train_claims) + len(dev_claims) + len(test_claims)
    print(f"  Total claims across all splits               : {total_claims:,}")

    print_section("3. DATASET FIELD NAMES AND DATA TYPES")
    print_field_summary("corpus.jsonl", corpus)
    print_field_summary("claims_train.jsonl", train_claims)
    print_field_summary("claims_dev.jsonl", dev_claims)
    print_field_summary("claims_test.jsonl", test_claims)

    corpus_by_id, corpus_validation = validate_corpus_records(corpus)
    train_validation = validate_claim_records(train_claims, "train", corpus_by_id, is_labeled=True)
    dev_validation = validate_claim_records(dev_claims, "dev", corpus_by_id, is_labeled=True)
    test_validation = validate_claim_records(test_claims, "test", corpus_by_id, is_labeled=False)

    print_samples(corpus, corpus_by_id, train_claims, test_claims)

    print_section("5. EVIDENCE & LABEL DISTRIBUTIONS (LABELED SPLITS)")
    for split_name, records in (("train", train_claims), ("dev", dev_claims)):
        summary = summarize_labeled_split(records)
        print(f"\n[{split_name.upper()} SPLIT]")
        print(f"  Total claims                        : {summary['total_claims']}")
        print(f"  Claims WITH annotated evidence      : {summary['claims_with_evidence']}")
        print(f"  Claims WITHOUT annotated evidence   : {summary['claims_without_evidence']}")
        print(
            "  Claims citing >1 evidence doc       : "
            f"{summary['claims_with_multiple_evidence_docs']}"
        )
        print(
            "  Claims with >1 rationale entry      : "
            f"{summary['claims_with_multiple_rationales']}"
        )
        print("  Rationale-level label distribution  :")
        for label, count in sorted(summary["rationale_label_counts"].items()):
            print(f"    - {label:<12}: {count}")
        print("  Claim-level annotation distribution :")
        for category, count in sorted(summary["claim_category_counts"].items()):
            print(f"    - {category:<24}: {count}")

    print("\n[TEST SPLIT]")
    print(f"  Total claims                        : {len(test_claims)}")
    print("  Annotation status                   : Unlabeled (no 'evidence' field provided)")

    print_relationship_explanation()

    print_section("7. DATA INTEGRITY & CROSS-REFERENCE VALIDATION")
    print(f"  JSONL parse errors across all files : {len(parse_errors)}")
    if parse_errors:
        for err in parse_errors[:10]:
            print(f"    ! {err}")

    print("\n  [Corpus Validation]")
    print(f"    Total records     : {corpus_validation['total_records']}")
    print(f"    Unique valid docs : {corpus_validation['unique_valid_docs']}")
    print(f"    Duplicate doc_ids : {corpus_validation['duplicate_doc_ids']}")
    print(f"    Malformed records : {corpus_validation['malformed_records']}")

    for val in (train_validation, dev_validation, test_validation):
        print(f"\n  [Claims Validation: {val['split']}]")
        print(f"    Total records               : {val['total_records']}")
        print(f"    Unique claim IDs            : {val['unique_claim_ids']}")
        print(f"    Duplicate claim IDs         : {val['duplicate_claim_ids']}")
        print(f"    Malformed records           : {val['malformed_records']}")
        if val["split"] != "test":
            print(
                f"    Cited doc IDs valid         : {val['valid_cited_doc_refs']}/"
                f"{val['cited_doc_refs_checked']} (missing: {val['missing_cited_doc_refs']})"
            )
            print(
                f"    Evidence doc IDs valid      : {val['valid_evidence_doc_refs']}/"
                f"{val['evidence_doc_refs_checked']} (missing: {val['missing_evidence_doc_refs']})"
            )
            print(
                f"    Evidence sentence idx valid : {val['valid_sentence_indices']}/"
                f"{val['sentence_indices_checked']} (invalid: {val['invalid_sentence_indices']})"
            )
        if val["errors"]:
            print("    Sample errors:")
            for err in val["errors"][:5]:
                print(f"      ! {err}")


if __name__ == "__main__":
    main()
