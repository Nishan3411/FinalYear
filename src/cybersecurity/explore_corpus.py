"""Explore, validate, and summarize the unified CyberVerify AI evidence corpus."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any

from src.cybersecurity.config import PROJECT_NAME, RESEARCH_TITLE, CyberPaths
from src.explore_dataset import load_jsonl, print_section
from src.preprocessing.text_utils import write_json


REQUIRED_CORPUS_FIELDS: tuple[str, ...] = (
    "doc_id",
    "parent_doc_id",
    "source",
    "source_version",
    "source_url",
    "title",
    "category",
    "section",
    "original_text",
    "normalized_text",
    "searchable_text",
    "keywords",
    "cwe_id",
    "license",
    "collected_at",
)


def analyze_cybersecurity_corpus(
    records: list[dict[str, Any]],
    source_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and compute comprehensive statistics over cybersecurity corpus records."""
    seen_doc_ids: set[str] = set()
    duplicate_doc_ids: list[str] = []

    text_to_doc_ids: dict[str, list[str]] = defaultdict(list)
    docs_by_source: dict[str, set[str]] = defaultdict(set)
    passages_by_source: Counter[str] = Counter()
    passages_by_category: Counter[str] = Counter()
    observed_source_versions: dict[str, set[str]] = defaultdict(set)

    missing_source_references: list[dict[str, Any]] = []
    empty_passages: list[dict[str, Any]] = []
    invalid_records: list[dict[str, Any]] = []

    char_lengths: list[int] = []
    word_lengths: list[int] = []

    for index, record in enumerate(records):
        if not isinstance(record, dict):
            invalid_records.append(
                {"index": index, "doc_id": None, "reason": "record is not a dictionary"}
            )
            continue

        doc_id = record.get("doc_id")
        missing_fields = [field for field in REQUIRED_CORPUS_FIELDS if field not in record]
        record_errors: list[str] = []
        if missing_fields:
            record_errors.append(f"missing fields: {', '.join(missing_fields)}")

        if not isinstance(doc_id, str) or not doc_id.strip():
            record_errors.append("invalid or empty 'doc_id'")
        elif doc_id in seen_doc_ids:
            duplicate_doc_ids.append(doc_id)
            record_errors.append(f"duplicate doc_id '{doc_id}'")
        else:
            seen_doc_ids.add(doc_id)

        if not isinstance(record.get("keywords"), list):
            record_errors.append("'keywords' must be a list")

        source = record.get("source")
        parent_doc_id = record.get("parent_doc_id")
        source_url = record.get("source_url")
        source_version = record.get("source_version")
        category = record.get("category")

        if (
            not isinstance(source_url, str)
            or not source_url.startswith("https://")
            or not isinstance(parent_doc_id, str)
            or not parent_doc_id.strip()
        ):
            missing_source_references.append(
                {
                    "index": index,
                    "doc_id": doc_id,
                    "parent_doc_id": parent_doc_id,
                    "source_url": source_url,
                }
            )

        original_text = record.get("original_text")
        normalized_text = record.get("normalized_text")
        searchable_text = record.get("searchable_text")
        if (
            not isinstance(original_text, str)
            or not original_text.strip()
            or not isinstance(normalized_text, str)
            or not normalized_text.strip()
            or not isinstance(searchable_text, str)
            or not searchable_text.strip()
        ):
            empty_passages.append({"index": index, "doc_id": doc_id})

        if record_errors:
            invalid_records.append(
                {"index": index, "doc_id": doc_id, "errors": record_errors}
            )
            continue

        if isinstance(source, str) and source.strip():
            passages_by_source[source] += 1
            if isinstance(parent_doc_id, str) and parent_doc_id.strip():
                docs_by_source[source].add(parent_doc_id)
            if isinstance(source_version, str) and source_version.strip():
                observed_source_versions[source].add(source_version)

        if isinstance(category, str) and category.strip():
            passages_by_category[category] += 1

        if isinstance(normalized_text, str) and normalized_text.strip():
            char_lengths.append(len(normalized_text))
            word_lengths.append(len(normalized_text.split()))
            text_to_doc_ids[normalized_text].append(str(doc_id))

    duplicate_text_groups = [
        {"normalized_text": text[:160], "count": len(ids), "doc_ids": ids}
        for text, ids in text_to_doc_ids.items()
        if len(ids) > 1
    ]
    duplicate_passage_excess_count = sum(len(ids) - 1 for ids in text_to_doc_ids.values() if len(ids) > 1)

    return {
        "project_name": PROJECT_NAME,
        "research_title": RESEARCH_TITLE,
        "total_source_documents": sum(len(doc_ids) for doc_ids in docs_by_source.values()),
        "total_evidence_passages": len(records),
        "documents_per_source": {k: len(v) for k, v in sorted(docs_by_source.items())},
        "passages_per_source": dict(sorted(passages_by_source.items())),
        "passages_per_category": dict(
            sorted(passages_by_category.items(), key=lambda item: (-item[1], item[0]))
        ),
        "average_passage_length": {
            "characters": round(sum(char_lengths) / len(char_lengths), 2) if char_lengths else 0.0,
            "words": round(sum(word_lengths) / len(word_lengths), 2) if word_lengths else 0.0,
            "min_characters": min(char_lengths) if char_lengths else 0,
            "max_characters": max(char_lengths) if char_lengths else 0,
        },
        "duplicate_passages": {
            "duplicate_doc_id_count": len(duplicate_doc_ids),
            "duplicate_doc_ids": duplicate_doc_ids[:20],
            "duplicate_normalized_text_groups": len(duplicate_text_groups),
            "duplicate_normalized_text_excess_passages": duplicate_passage_excess_count,
            "sample_duplicate_groups": duplicate_text_groups[:5],
        },
        "missing_source_references_count": len(missing_source_references),
        "missing_source_references": missing_source_references[:20],
        "empty_passages_count": len(empty_passages),
        "empty_passages": empty_passages[:20],
        "invalid_records_count": len(invalid_records),
        "invalid_records": invalid_records[:20],
        "source_versions": {
            "observed_in_corpus": {k: sorted(v) for k, v in sorted(observed_source_versions.items())},
            "source_manifest": source_manifest.get("sources", {}) if source_manifest else {},
        },
    }


def select_representative_examples(
    records: list[dict[str, Any]],
    *,
    owasp_count: int = 3,
    cwe_count: int = 3,
) -> list[dict[str, Any]]:
    """Select diverse real evidence passage examples from both OWASP and MITRE CWE."""
    examples: list[dict[str, Any]] = []

    owasp_seen_cats: set[str] = set()
    for rec in records:
        if rec.get("source") != "owasp_cheatsheet_series":
            continue
        cat = str(rec.get("category", ""))
        if cat not in owasp_seen_cats and len(rec.get("normalized_text", "")) >= 150:
            owasp_seen_cats.add(cat)
            examples.append(rec)
            if len(examples) >= owasp_count:
                break

    preferred_cwes = ("CWE-89", "CWE-79", "CWE-1004", "CWE-352", "CWE-918")
    selected_cwe_records: list[dict[str, Any]] = []
    for cwe_id in preferred_cwes:
        match = next(
            (
                rec
                for rec in records
                if rec.get("source") == "mitre_cwe"
                and rec.get("cwe_id") == cwe_id
                and len(rec.get("normalized_text", "")) >= 150
            ),
            None,
        )
        if match is not None:
            selected_cwe_records.append(match)
        if len(selected_cwe_records) >= cwe_count:
            break

    if len(selected_cwe_records) < cwe_count:
        used_ids = {rec.get("doc_id") for rec in selected_cwe_records}
        for rec in records:
            if rec.get("source") == "mitre_cwe" and rec.get("doc_id") not in used_ids:
                selected_cwe_records.append(rec)
                used_ids.add(rec.get("doc_id"))
                if len(selected_cwe_records) >= cwe_count:
                    break

    examples.extend(selected_cwe_records)
    return examples


def print_exploration_report(
    report: dict[str, Any],
    examples: list[dict[str, Any]],
) -> None:
    """Print a clean, readable exploration report and real evidence examples."""
    print_section(f"{report['project_name']} — CYBERSECURITY CORPUS EXPLORATION")
    print(f"Research Title : {report['research_title']}")
    print(f"Source Docs    : {report['total_source_documents']:,}")
    print(f"Passages       : {report['total_evidence_passages']:,}")

    print_section("1. DOCUMENTS & PASSAGES PER SOURCE")
    for source, doc_count in report["documents_per_source"].items():
        passage_count = report["passages_per_source"].get(source, 0)
        print(f"  - {source:<26}: {doc_count:>4} docs | {passage_count:>5} passages")

    print_section("2. PASSAGES PER CYBERSECURITY CATEGORY")
    for category, count in report["passages_per_category"].items():
        print(f"  - {category:<30}: {count:>5}")

    print_section("3. PASSAGE LENGTH & DATA QUALITY CHECKS")
    avg = report["average_passage_length"]
    dup = report["duplicate_passages"]
    print(f"  - Average passage length (chars)    : {avg['characters']:.2f} (min={avg['min_characters']}, max={avg['max_characters']})")
    print(f"  - Average passage length (words)    : {avg['words']:.2f}")
    print(f"  - Duplicate doc_ids                 : {dup['duplicate_doc_id_count']}")
    print(f"  - Duplicate text groups             : {dup['duplicate_normalized_text_groups']} (excess={dup['duplicate_normalized_text_excess_passages']})")
    print(f"  - Missing source references         : {report['missing_source_references_count']}")
    print(f"  - Empty passages                    : {report['empty_passages_count']}")
    print(f"  - Invalid records                   : {report['invalid_records_count']}")

    print_section("4. SOURCE VERSION INFORMATION")
    for source, versions in report["source_versions"]["observed_in_corpus"].items():
        print(f"  - {source}: {', '.join(versions)}")
    manifest_sources = report["source_versions"].get("source_manifest", {})
    if "owasp_cheatsheet_series" in manifest_sources:
        owasp_meta = manifest_sources["owasp_cheatsheet_series"]
        print(f"    OWASP commit : {owasp_meta.get('commit_sha')} ({owasp_meta.get('commit_date')})")
    if "mitre_cwe" in manifest_sources:
        cwe_meta = manifest_sources["mitre_cwe"]
        print(f"    MITRE CWE    : v{cwe_meta.get('cwe_version')} ({cwe_meta.get('cwe_release_date')})")

    print_section(f"5. REAL CYBERSECURITY EVIDENCE EXAMPLES ({len(examples)} SAMPLES)")
    for idx, ex in enumerate(examples, start=1):
        print(f"\n[Example {idx}] {ex['doc_id']}")
        print(f"  Source   : {ex['source']} ({ex['source_version']})")
        print(f"  Title    : {ex['title']}")
        print(f"  Category : {ex['category']} | Section: {ex['section']}")
        print(f"  CWE ID   : {ex['cwe_id']}")
        print(f"  URL      : {ex['source_url']}")
        print(f"  Keywords : {', '.join(ex['keywords'][:8])}")
        preview = ex["normalized_text"]
        if len(preview) > 420:
            preview = preview[:417] + "..."
        print(f"  Evidence : {preview}")


def run_exploration(paths: CyberPaths | None = None) -> dict[str, Any]:
    """Load the processed cybersecurity corpus, analyze it, print, and save report."""
    resolved_paths = paths if paths is not None else CyberPaths.from_project_root()
    corpus_path = resolved_paths.processed_dir / "corpus.jsonl"
    manifest_path = resolved_paths.processed_dir / "source_manifest.json"
    report_path = resolved_paths.outputs_dir / "corpus_exploration_report.json"

    parse_errors: list[str] = []
    records = load_jsonl(corpus_path, parse_errors=parse_errors)
    source_manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else None
    )

    report = analyze_cybersecurity_corpus(records, source_manifest=source_manifest)
    report["jsonl_parse_errors_count"] = len(parse_errors)
    report["jsonl_parse_errors"] = parse_errors[:20]

    examples = select_representative_examples(records)
    report["sample_examples"] = [
        {
            "doc_id": ex["doc_id"],
            "source": ex["source"],
            "title": ex["title"],
            "category": ex["category"],
            "section": ex["section"],
            "cwe_id": ex["cwe_id"],
            "source_url": ex["source_url"],
            "normalized_text": ex["normalized_text"],
        }
        for ex in examples
    ]

    write_json(report, report_path)
    print_exploration_report(report, examples)
    return report


def main() -> None:
    """CLI entry point for cybersecurity corpus exploration."""
    parser = argparse.ArgumentParser(
        description="Explore and validate the CyberVerify AI cybersecurity evidence corpus."
    )
    parser.parse_args()
    run_exploration()


if __name__ == "__main__":
    main()
