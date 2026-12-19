"""Reproducible collector for official MITRE CWE XML catalog data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

from src.cybersecurity.config import (
    CWE_DOWNLOADS_PAGE_URL,
    CWE_DOWNLOAD_URL,
    CWE_LICENSE,
    CWE_TERMS_URL,
    CWE_WEBSITE_URL,
    CyberPaths,
)
from src.cybersecurity.io_utils import (
    atomic_write_bytes,
    compute_sha256,
    download_with_retries,
    safe_extract_zip,
    utc_now_iso,
)
from src.preprocessing.text_utils import write_json


def _strip_xml_ns(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def inspect_cwe_xml_catalog(xml_path: Path) -> dict[str, Any]:
    """Validate an extracted MITRE CWE XML file and extract version and catalog counts."""
    if not xml_path.is_file():
        raise FileNotFoundError(f"CWE XML file not found: {xml_path}")

    tree = ET.parse(xml_path)
    root = tree.getroot()
    if _strip_xml_ns(root.tag) != "Weakness_Catalog":
        raise ValueError(
            f"Unexpected root XML element {root.tag!r} in {xml_path}; expected 'Weakness_Catalog'."
        )

    weakness_count = 0
    deprecated_weakness_count = 0
    category_count = 0
    view_count = 0

    for child in root:
        section = _strip_xml_ns(child.tag)
        if section == "Weaknesses":
            for item in child:
                if _strip_xml_ns(item.tag) == "Weakness":
                    weakness_count += 1
                    if item.attrib.get("Status") in {"Deprecated", "Obsolete"}:
                        deprecated_weakness_count += 1
        elif section == "Categories":
            category_count += sum(1 for item in child if _strip_xml_ns(item.tag) == "Category")
        elif section == "Views":
            view_count += sum(1 for item in child if _strip_xml_ns(item.tag) == "View")

    if weakness_count == 0:
        raise ValueError(f"CWE XML catalog {xml_path} contains zero <Weakness> elements.")

    return {
        "catalog_name": root.attrib.get("Name", ""),
        "cwe_version": root.attrib.get("Version", ""),
        "cwe_release_date": root.attrib.get("Date", ""),
        "weakness_count": weakness_count,
        "active_weakness_count": weakness_count - deprecated_weakness_count,
        "deprecated_or_obsolete_weakness_count": deprecated_weakness_count,
        "category_count": category_count,
        "view_count": view_count,
    }


def collect_cwe_catalog(
    *,
    paths: CyberPaths | None = None,
    download_url: str = CWE_DOWNLOAD_URL,
    force: bool = False,
) -> dict[str, Any]:
    """Download, verify, safely extract, and catalog the official MITRE CWE XML dataset.

    Args:
        paths: Optional `CyberPaths` instance. Defaults to project root layout.
        download_url: Official MITRE CWE XML ZIP URL.
        force: Re-download and re-extract even if verified files already exist.

    Returns:
        Manifest dictionary written to `cwe_manifest.json`.
    """
    resolved_paths = paths if paths is not None else CyberPaths.from_project_root()
    resolved_paths.ensure_directories()

    archive_path = resolved_paths.raw_cwe_dir / "cwec_latest.xml.zip"
    extract_dir = resolved_paths.raw_cwe_dir / "extracted"
    manifest_path = resolved_paths.raw_cwe_dir / "cwe_manifest.json"

    if not force and manifest_path.is_file() and archive_path.is_file():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            existing_xml_rel = existing.get("xml_path")
            existing_xml_path = (
                resolved_paths.project_root / existing_xml_rel if existing_xml_rel else None
            )
            if (
                existing_xml_path is not None
                and existing_xml_path.is_file()
                and compute_sha256(archive_path) == existing.get("archive_sha256")
                and compute_sha256(existing_xml_path) == existing.get("xml_sha256")
            ):
                return existing
        except (OSError, json.JSONDecodeError):
            pass

    payload, download_meta = download_with_retries(download_url)
    atomic_write_bytes(archive_path, payload)

    extracted_files = safe_extract_zip(archive_path, extract_dir)
    xml_candidates = sorted(
        path for path in extracted_files if path.suffix.lower() == ".xml"
    )
    if not xml_candidates:
        raise ValueError(
            f"No XML file found after extracting {archive_path}; got {extracted_files}"
        )
    xml_path = xml_candidates[0]
    catalog_info = inspect_cwe_xml_catalog(xml_path)

    def _rel(path: Path) -> str:
        return (
            str(path.relative_to(resolved_paths.project_root))
            if path.is_relative_to(resolved_paths.project_root)
            else str(path)
        )

    manifest: dict[str, Any] = {
        "source": "mitre_cwe",
        "source_name": "MITRE Common Weakness Enumeration (CWE)",
        "website_url": CWE_WEBSITE_URL,
        "downloads_page_url": CWE_DOWNLOADS_PAGE_URL,
        "download_url": download_url,
        "resolved_url": download_meta["resolved_url"],
        "terms_url": CWE_TERMS_URL,
        "license": CWE_LICENSE,
        "collected_at": utc_now_iso(),
        "etag": download_meta.get("etag"),
        "last_modified": download_meta.get("last_modified"),
        "archive_path": _rel(archive_path),
        "archive_sha256": download_meta["sha256"],
        "archive_size_bytes": download_meta["size_bytes"],
        "xml_path": _rel(xml_path),
        "xml_sha256": compute_sha256(xml_path),
        "xml_size_bytes": xml_path.stat().st_size,
        **catalog_info,
    }
    write_json(manifest, manifest_path)
    return manifest


def main() -> None:
    """CLI entry point for MITRE CWE collection."""
    parser = argparse.ArgumentParser(description="Collect official MITRE CWE XML catalog.")
    parser.add_argument("--force", action="store_true", help="Re-download and re-extract.")
    args = parser.parse_args()

    manifest = collect_cwe_catalog(force=args.force)
    print(
        f"MITRE CWE collection complete: version={manifest['cwe_version']} "
        f"(release={manifest['cwe_release_date']}), "
        f"weaknesses={manifest['weakness_count']} "
        f"(active={manifest['active_weakness_count']})."
    )


if __name__ == "__main__":
    main()
