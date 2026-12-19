"""Storage, record construction, and validation for human-annotated cybersecurity claims.

Records follow `data/processed/cybersecurity/benchmark_schema.json`. This module is
UI-independent so the Streamlit labelling app and unit tests share the same rules.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
from typing import Any, Iterable

import jsonschema

from src.common.file_io import load_jsonl
from src.cybersecurity.config import VERDICT_LABELS, CyberPaths
from src.cybersecurity.io_utils import atomic_write_bytes, utc_now_iso


ANNOTATED_CLAIMS_FILENAME = "claims_annotated.jsonl"
CANDIDATE_CLAIMS_FILENAME = "candidate_claims_unverified.jsonl"
SCHEMA_FILENAME = "benchmark_schema.json"

CLAIM_ID_PREFIX = "CV-CLAIM-"
_CLAIM_ID_PATTERN = re.compile(rf"^{re.escape(CLAIM_ID_PREFIX)}(\d+)$")

# The labelling tool performs primary annotation only. Approval requires an
# independent second reviewer (see annotation_template.json), so it is never set here.
ANNOTATOR_STATUSES: tuple[str, ...] = ("annotated_draft", "annotated_complete")
EVIDENCE_LABELS: tuple[str, ...] = ("SUPPORTS", "REFUTES")


def processed_dir() -> Path:
    """Return the processed cybersecurity data directory."""
    return CyberPaths.from_project_root().processed_dir


def default_annotated_path() -> Path:
    """Return the path of the annotated claims file."""
    return processed_dir() / ANNOTATED_CLAIMS_FILENAME


def default_candidates_path() -> Path:
    """Return the path of the unverified candidate claims file."""
    return processed_dir() / CANDIDATE_CLAIMS_FILENAME


def load_schema(schema_path: Path | None = None) -> dict[str, Any]:
    """Load the benchmark JSON schema."""
    path = schema_path if schema_path is not None else processed_dir() / SCHEMA_FILENAME
    return json.loads(path.read_text(encoding="utf-8"))


def load_claims(path: Path) -> list[dict[str, Any]]:
    """Load claim records from JSONL, returning `[]` if the file does not exist yet."""
    if not path.is_file():
        return []
    return load_jsonl(path)


def save_claims(records: Iterable[dict[str, Any]], path: Path) -> int:
    """Atomically write claim records to JSONL, sorted by claim ID. Returns the count."""
    ordered = sorted(records, key=lambda r: claim_id_sort_key(r["claim_id"]))
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ordered)
    atomic_write_bytes(path, payload.encode("utf-8"))
    return len(ordered)


def claim_id_sort_key(claim_id: str) -> tuple[int, str]:
    """Sort `CV-CLAIM-NNNN` IDs numerically; unknown formats sort last."""
    match = _CLAIM_ID_PATTERN.match(claim_id)
    return (int(match.group(1)), claim_id) if match else (10**9, claim_id)


def next_claim_id(existing_ids: Iterable[str]) -> str:
    """Return the next free `CV-CLAIM-NNNN` ID after the highest existing number."""
    highest = 0
    for claim_id in existing_ids:
        match = _CLAIM_ID_PATTERN.match(claim_id)
        if match:
            highest = max(highest, int(match.group(1)))
    return f"{CLAIM_ID_PREFIX}{highest + 1:04d}"


def normalize_claim_for_dedup(text: str) -> str:
    """Normalize claim text for duplicate detection (case, whitespace, end punctuation)."""
    return " ".join(text.lower().split()).rstrip(" .!?")


def _unique_in_order(values: Iterable[Any]) -> list[Any]:
    seen: set[Any] = set()
    ordered: list[Any] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            ordered.append(value)
    return ordered


def build_record(
    *,
    claim_id: str,
    claim: str,
    category: str,
    label: str | None,
    passages: list[dict[str, Any]],
    rationale: str,
    annotation_status: str,
    split_group_id: str = "",
    search_queries: Iterable[str] = (),
    reviewer_status: str = "pending_human_review",
) -> dict[str, Any]:
    """Build a benchmark record from the annotator's inputs and selected corpus passages.

    `evidence_*` and `source_urls` are derived from `passages` (corpus records), so
    cited text is always copied verbatim from `normalized_text`.
    """
    record: dict[str, Any] = {
        "claim_id": claim_id,
        "claim": " ".join(claim.split()),
        "category": category,
        "label": label,
        "evidence_doc_ids": _unique_in_order(p.get("parent_doc_id") for p in passages),
        "evidence_passage_ids": [p["doc_id"] for p in passages],
        "evidence_text": [p["normalized_text"] for p in passages],
        "source_urls": _unique_in_order(p.get("source_url") for p in passages),
        "annotation_rationale": rationale.strip(),
        "annotation_status": annotation_status,
        "reviewer_status": reviewer_status,
        "search_queries": _unique_in_order(q.strip() for q in search_queries),
        "annotated_at": utc_now_iso(),
    }
    if split_group_id.strip():
        record["split_group_id"] = split_group_id.strip()
    return record


def validate_record(
    record: dict[str, Any],
    schema: dict[str, Any],
    other_records: Iterable[dict[str, Any]] = (),
    corpus_by_id: dict[str, dict[str, Any]] | None = None,
) -> list[str]:
    """Return a list of human-readable problems; an empty list means the record is valid.

    Checks the JSON schema plus annotation rules:
    - SUPPORTS / REFUTES must cite at least one passage.
    - NOT_ENOUGH_INFO must cite no passages (the corpus lacks evidence by definition).
    - A completed annotation needs a label and a rationale.
    - Cited passages must exist in the corpus and their text must match exactly.
    - Claim text must not duplicate another record.
    - This tool never sets reviewer_status to "approved".
    """
    problems: list[str] = []

    validator = jsonschema.Draft202012Validator(schema)
    for error in sorted(validator.iter_errors(record), key=lambda e: list(e.path)):
        location = ".".join(str(p) for p in error.path) or "record"
        problems.append(f"Schema: {location}: {error.message}")

    label = record.get("label")
    passage_ids = record.get("evidence_passage_ids") or []
    status = record.get("annotation_status")

    if label in EVIDENCE_LABELS and not passage_ids:
        problems.append(f"{label} needs at least one evidence passage.")
    if label == "NOT_ENOUGH_INFO" and passage_ids:
        problems.append("NOT_ENOUGH_INFO must not cite evidence passages; remove them or change the label.")
    if label is not None and label not in VERDICT_LABELS:
        problems.append(f"Unknown label {label!r}.")
    if status == "annotated_complete":
        if label is None:
            problems.append("A completed annotation needs a label.")
        if not str(record.get("annotation_rationale", "")).strip():
            problems.append("A completed annotation needs a rationale.")
    if status not in ANNOTATOR_STATUSES and status != "unverified_candidate":
        problems.append(f"Unexpected annotation_status {status!r}.")
    if record.get("reviewer_status") == "approved":
        problems.append("Approval must come from an independent second reviewer, not the labelling tool.")
    if len(set(passage_ids)) != len(passage_ids):
        problems.append("The same evidence passage is cited more than once.")

    if corpus_by_id is not None:
        texts = record.get("evidence_text") or []
        for idx, passage_id in enumerate(passage_ids):
            passage = corpus_by_id.get(passage_id)
            if passage is None:
                problems.append(f"Evidence passage {passage_id!r} is not in the corpus.")
            elif idx >= len(texts) or texts[idx] != passage.get("normalized_text"):
                problems.append(f"Evidence text for {passage_id!r} does not match the corpus.")

    claim_key = normalize_claim_for_dedup(str(record.get("claim", "")))
    for other in other_records:
        if other.get("claim_id") == record.get("claim_id"):
            continue
        if normalize_claim_for_dedup(str(other.get("claim", ""))) == claim_key:
            problems.append(f"Same claim text as {other.get('claim_id')}.")

    return problems


def upsert_record(records: list[dict[str, Any]], record: dict[str, Any]) -> list[dict[str, Any]]:
    """Return a new list with `record` replacing any record with the same claim_id."""
    kept = [r for r in records if r.get("claim_id") != record["claim_id"]]
    kept.append(record)
    return sorted(kept, key=lambda r: claim_id_sort_key(r["claim_id"]))


def summarize_claims(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Count records by label, category, annotation status, and average evidence passages."""
    records = list(records)
    labels = Counter(r.get("label") or "UNLABELLED" for r in records)
    evidence_counts = [len(r.get("evidence_passage_ids") or []) for r in records if r.get("label") in EVIDENCE_LABELS]
    return {
        "total": len(records),
        "by_label": {name: labels.get(name, 0) for name in (*VERDICT_LABELS, "UNLABELLED")},
        "by_category": dict(sorted(Counter(r.get("category") for r in records).items())),
        "by_status": dict(sorted(Counter(r.get("annotation_status") for r in records).items())),
        "avg_passages_per_evidence_claim": (
            sum(evidence_counts) / len(evidence_counts) if evidence_counts else 0.0
        ),
    }
