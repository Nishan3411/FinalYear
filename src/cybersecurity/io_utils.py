"""Shared download, checksum, atomic I/O, and safe archive extraction helpers."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path, PurePosixPath
import stat
import time
from typing import Any
import zipfile

import requests

from src.cybersecurity.config import (
    MAX_DOWNLOAD_BYTES,
    MAX_DOWNLOAD_RETRIES,
    MAX_EXTRACTED_ARCHIVE_BYTES,
    PROJECT_NAME,
    REQUEST_TIMEOUT_SECONDS,
    RETRY_BACKOFF_SECONDS,
)


DEFAULT_HEADERS: dict[str, str] = {
    "User-Agent": f"{PROJECT_NAME.replace(' ', '')}/1.0 (Research Data Collector)",
}


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_bytes_sha256(data: bytes) -> str:
    """Compute lowercase hexadecimal SHA-256 digest for an in-memory byte buffer."""
    return hashlib.sha256(data).hexdigest()


def compute_sha256(file_path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest for a file on disk."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_bytes(target_path: Path, data: bytes) -> None:
    """Write bytes atomically via a temporary file in the destination directory."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp")
    try:
        tmp_path.write_bytes(data)
        tmp_path.replace(target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def download_with_retries(
    url: str,
    *,
    timeout: int = REQUEST_TIMEOUT_SECONDS,
    max_retries: int = MAX_DOWNLOAD_RETRIES,
    backoff_seconds: float = RETRY_BACKOFF_SECONDS,
    max_bytes: int = MAX_DOWNLOAD_BYTES,
    headers: dict[str, str] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Download a URL with retries, streaming size caps, and validation.

    Args:
        url: HTTPS URL to fetch.
        timeout: Per-request timeout in seconds.
        max_retries: Maximum number of attempts before raising.
        backoff_seconds: Base delay between failed attempts.
        max_bytes: Safety ceiling on downloaded payload size.
        headers: Optional HTTP request headers merged over `DEFAULT_HEADERS`.

    Returns:
        Tuple of `(payload_bytes, metadata)` where `metadata` includes final URL,
        HTTP status code, content type, byte length, and SHA-256 checksum.

    Raises:
        ValueError: If the URL is non-HTTPS, payload is empty, or exceeds `max_bytes`.
        RuntimeError: If all download attempts fail.
    """
    if not url.startswith("https://"):
        raise ValueError(f"Only HTTPS URLs are permitted for downloads, got: {url!r}")

    merged_headers = dict(DEFAULT_HEADERS)
    if headers:
        merged_headers.update(headers)

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            with requests.get(
                url,
                headers=merged_headers,
                timeout=timeout,
                stream=True,
                allow_redirects=True,
            ) as response:
                response.raise_for_status()
                chunks: list[bytes] = []
                total_bytes = 0
                for chunk in response.iter_content(chunk_size=65536):
                    if not chunk:
                        continue
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise ValueError(
                            f"Download from {url} exceeded safety ceiling of {max_bytes} bytes."
                        )
                    chunks.append(chunk)

                payload = b"".join(chunks)
                if not payload:
                    raise ValueError(f"Downloaded empty response from {url}")

                metadata: dict[str, Any] = {
                    "requested_url": url,
                    "resolved_url": response.url,
                    "status_code": response.status_code,
                    "content_type": response.headers.get("Content-Type", ""),
                    "etag": response.headers.get("ETag"),
                    "last_modified": response.headers.get("Last-Modified"),
                    "size_bytes": len(payload),
                    "sha256": compute_bytes_sha256(payload),
                }
                return payload, metadata
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(backoff_seconds * attempt)

    raise RuntimeError(
        f"Failed to download {url} after {max_retries} attempts: {last_error}"
    ) from last_error


def _validate_archive_member(member_name: str, external_attr: int) -> PurePosixPath:
    """Validate a ZIP member path and file mode against traversal and symlinks."""
    normalized = member_name.replace("\\", "/")
    posix_path = PurePosixPath(normalized)

    if not normalized or posix_path.is_absolute() or normalized.startswith("/"):
        raise ValueError(f"Unsafe absolute path inside archive: {member_name!r}")
    if ":" in posix_path.parts[0]:
        raise ValueError(f"Unsafe drive-qualified path inside archive: {member_name!r}")
    if ".." in posix_path.parts:
        raise ValueError(f"Unsafe path traversal ('..') inside archive: {member_name!r}")

    unix_mode = (external_attr >> 16) & 0o170000
    if unix_mode == stat.S_IFLNK:
        raise ValueError(f"Refusing to extract symlink from archive: {member_name!r}")

    return posix_path


def safe_extract_zip(
    zip_path: Path,
    extract_dir: Path,
    *,
    max_total_bytes: int = MAX_EXTRACTED_ARCHIVE_BYTES,
) -> list[Path]:
    """Safely extract a ZIP archive while preventing path traversal and zip bombs.

    Args:
        zip_path: Path to the source `.zip` file.
        extract_dir: Destination directory for extracted files.
        max_total_bytes: Maximum cumulative uncompressed bytes allowed.

    Returns:
        List of extracted file paths (excluding directory entries).

    Raises:
        ValueError: If the archive is invalid or contains unsafe entries/sizes.
    """
    if not zip_path.is_file():
        raise FileNotFoundError(f"ZIP archive not found: {zip_path}")

    resolved_root = extract_dir.resolve()
    resolved_root.mkdir(parents=True, exist_ok=True)
    extracted_files: list[Path] = []
    cumulative_bytes = 0

    try:
        with zipfile.ZipFile(zip_path, "r") as archive:
            bad_member = archive.testzip()
            if bad_member is not None:
                raise ValueError(f"Corrupt ZIP member detected: {bad_member}")

            for info in archive.infolist():
                posix_path = _validate_archive_member(info.filename, info.external_attr)
                if info.is_dir():
                    continue

                if info.file_size < 0:
                    raise ValueError(f"Invalid negative file size for {info.filename!r}")
                cumulative_bytes += info.file_size
                if cumulative_bytes > max_total_bytes:
                    raise ValueError(
                        f"Archive uncompressed size exceeds safety ceiling ({max_total_bytes} bytes)."
                    )

                destination = (resolved_root / Path(*posix_path.parts)).resolve()
                if not destination.is_relative_to(resolved_root):
                    raise ValueError(
                        f"Archive member escapes target directory: {info.filename!r}"
                    )

                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info, "r") as src_handle:
                    data = src_handle.read(max_total_bytes + 1)
                if len(data) > max_total_bytes:
                    raise ValueError(
                        f"Decompressed member {info.filename!r} exceeded safety ceiling."
                    )
                atomic_write_bytes(destination, data)
                extracted_files.append(destination)
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Invalid ZIP archive {zip_path}: {exc}") from exc

    return extracted_files
