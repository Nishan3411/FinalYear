"""Reproducible collector for authoritative OWASP Cheat Sheet Series Markdown files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.cybersecurity.config import (
    OWASP_API_BASE,
    OWASP_LICENSE,
    OWASP_RAW_URL_TEMPLATE,
    OWASP_REPO_URL,
    OWASP_TARGET_SHEETS,
    OWASP_WEBSITE_URL,
    CyberPaths,
    OwaspSheetSpec,
)
from src.cybersecurity.io_utils import (
    atomic_write_bytes,
    compute_sha256,
    download_with_retries,
    utc_now_iso,
)
from src.preprocessing.text_utils import write_json


def resolve_owasp_commit(commit_sha: str | None = None) -> dict[str, str]:
    """Resolve the OWASP CheatSheetSeries Git commit SHA and commit date via GitHub API."""
    repo_bytes, _ = download_with_retries(
        OWASP_API_BASE,
        headers={"Accept": "application/vnd.github+json"},
    )
    repo_meta = json.loads(repo_bytes.decode("utf-8"))
    default_branch = str(repo_meta.get("default_branch") or "master")
    ref = commit_sha or default_branch

    commit_bytes, _ = download_with_retries(
        f"{OWASP_API_BASE}/commits/{ref}",
        headers={"Accept": "application/vnd.github+json"},
    )
    commit_meta = json.loads(commit_bytes.decode("utf-8"))
    resolved_sha = str(commit_meta.get("sha") or "")
    if not resolved_sha:
        raise ValueError(f"Could not resolve commit SHA from GitHub response for ref {ref!r}")
    commit_date = str(
        commit_meta.get("commit", {}).get("committer", {}).get("date")
        or commit_meta.get("commit", {}).get("author", {}).get("date")
        or ""
    )
    return {
        "default_branch": default_branch,
        "commit_sha": resolved_sha,
        "commit_date": commit_date,
    }


def validate_owasp_markdown(content: str, filename: str) -> list[str]:
    """Validate downloaded OWASP Markdown content and return any issues found."""
    issues: list[str] = []
    stripped = content.strip()
    if not stripped:
        issues.append(f"{filename}: file is empty")
        return issues
    if not any(line.lstrip().startswith("#") for line in stripped.splitlines()):
        issues.append(f"{filename}: missing Markdown headings")
    if stripped.lstrip().startswith("# DEPRECATED:"):
        issues.append(f"{filename}: sheet is marked DEPRECATED")
    return issues


def _load_existing_manifest(manifest_path: Path) -> dict[str, Any] | None:
    if not manifest_path.is_file():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _is_existing_file_valid(
    local_path: Path,
    expected_sha256: str | None,
) -> bool:
    if not local_path.is_file() or not expected_sha256:
        return False
    return compute_sha256(local_path) == expected_sha256


def collect_owasp_cheatsheets(
    *,
    paths: CyberPaths | None = None,
    sheets: tuple[OwaspSheetSpec, ...] = OWASP_TARGET_SHEETS,
    commit_sha: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Collect authoritative OWASP Cheat Sheet Series Markdown files and write a manifest.

    Args:
        paths: Optional `CyberPaths` instance. Defaults to project root layout.
        sheets: Tuple of `OwaspSheetSpec` items to download.
        commit_sha: Optional explicit Git commit SHA to pin downloads.
        force: Re-download files even if valid local copies matching the manifest exist.

    Returns:
        Manifest dictionary written to `owasp_manifest.json`.
    """
    resolved_paths = paths if paths is not None else CyberPaths.from_project_root()
    resolved_paths.ensure_directories()

    sheets_dir = resolved_paths.raw_owasp_dir / "cheatsheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = resolved_paths.raw_owasp_dir / "owasp_manifest.json"
    existing_manifest = _load_existing_manifest(manifest_path)

    existing_by_filename: dict[str, dict[str, Any]] = {}
    if existing_manifest and isinstance(existing_manifest.get("files"), list):
        for entry in existing_manifest["files"]:
            if isinstance(entry, dict) and isinstance(entry.get("filename"), str):
                existing_by_filename[entry["filename"]] = entry

    commit_info: dict[str, str]
    network_errors: list[dict[str, str]] = []
    try:
        commit_info = resolve_owasp_commit(commit_sha=commit_sha)
    except Exception as exc:
        if (
            not force
            and existing_manifest
            and isinstance(existing_manifest.get("commit_sha"), str)
            and all(
                _is_existing_file_valid(
                    resolved_paths.project_root / existing_by_filename[spec.filename]["local_path"],
                    existing_by_filename[spec.filename].get("sha256"),
                )
                for spec in sheets
                if spec.filename in existing_by_filename
            )
            and len(existing_by_filename) >= len(sheets)
        ):
            return existing_manifest
        raise RuntimeError(f"Failed to resolve OWASP CheatSheetSeries commit: {exc}") from exc

    resolved_sha = commit_info["commit_sha"]
    collected_at = utc_now_iso()

    # Download repository LICENSE file for attribution integrity.
    license_path = resolved_paths.raw_owasp_dir / "LICENSE.md"
    license_sha256: str | None = existing_manifest.get("license_sha256") if existing_manifest else None
    license_url = f"https://raw.githubusercontent.com/OWASP/CheatSheetSeries/{resolved_sha}/LICENSE.md"
    if force or not _is_existing_file_valid(license_path, license_sha256):
        try:
            lic_bytes, lic_meta = download_with_retries(license_url)
            atomic_write_bytes(license_path, lic_bytes)
            license_sha256 = str(lic_meta["sha256"])
        except Exception as exc:
            network_errors.append({"filename": "LICENSE.md", "url": license_url, "error": str(exc)})

    collected_files: list[dict[str, Any]] = []
    validation_issues: list[str] = []

    for spec in sheets:
        local_path = sheets_dir / spec.filename
        raw_url = OWASP_RAW_URL_TEMPLATE.format(commit_sha=resolved_sha, filename=spec.filename)
        prev = existing_by_filename.get(spec.filename)

        reused_existing = (
            not force
            and prev is not None
            and prev.get("commit_sha") == resolved_sha
            and _is_existing_file_valid(local_path, prev.get("sha256"))
        )

        if reused_existing and prev is not None:
            collected_files.append(prev)
            continue

        try:
            payload, meta = download_with_retries(raw_url)
            text = payload.decode("utf-8")
            issues = validate_owasp_markdown(text, spec.filename)
            if issues:
                validation_issues.extend(issues)
            atomic_write_bytes(local_path, payload)
            rel_path = (
                str(local_path.relative_to(resolved_paths.project_root))
                if local_path.is_relative_to(resolved_paths.project_root)
                else str(local_path)
            )
            collected_files.append(
                {
                    "filename": spec.filename,
                    "slug": spec.slug,
                    "category": spec.category,
                    "commit_sha": resolved_sha,
                    "raw_url": raw_url,
                    "web_url": spec.web_url,
                    "local_path": rel_path,
                    "sha256": meta["sha256"],
                    "size_bytes": meta["size_bytes"],
                    "downloaded_at": collected_at,
                    "validation_issues": issues,
                    "status": "downloaded",
                }
            )
        except Exception as exc:
            network_errors.append({"filename": spec.filename, "url": raw_url, "error": str(exc)})

    manifest: dict[str, Any] = {
        "source": "owasp_cheatsheet_series",
        "source_name": "OWASP Cheat Sheet Series",
        "website_url": OWASP_WEBSITE_URL,
        "repository_url": OWASP_REPO_URL,
        "license": OWASP_LICENSE,
        "license_file": (
            str(license_path.relative_to(resolved_paths.project_root))
            if license_path.is_file() and license_path.is_relative_to(resolved_paths.project_root)
            else None
        ),
        "license_sha256": license_sha256,
        "default_branch": commit_info["default_branch"],
        "commit_sha": resolved_sha,
        "commit_date": commit_info["commit_date"],
        "collected_at": collected_at,
        "requested_sheet_count": len(sheets),
        "collected_sheet_count": len(collected_files),
        "failed_count": len(network_errors),
        "validation_issue_count": len(validation_issues),
        "validation_issues": validation_issues,
        "failed_downloads": network_errors,
        "files": collected_files,
    }
    write_json(manifest, manifest_path)
    return manifest


def main() -> None:
    """CLI entry point for OWASP Cheat Sheet Series collection."""
    parser = argparse.ArgumentParser(description="Collect OWASP Cheat Sheet Series documentation.")
    parser.add_argument("--commit-sha", default=None, help="Pin collection to a Git commit SHA.")
    parser.add_argument("--force", action="store_true", help="Re-download existing valid files.")
    args = parser.parse_args()

    manifest = collect_owasp_cheatsheets(commit_sha=args.commit_sha, force=args.force)
    print(
        f"OWASP collection complete: {manifest['collected_sheet_count']}/"
        f"{manifest['requested_sheet_count']} sheets collected "
        f"(commit={manifest['commit_sha'][:12]}, failed={manifest['failed_count']})."
    )


if __name__ == "__main__":
    main()
