"""Project-wide path resolution, JSONL loading, and console formatting helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def get_project_root() -> Path:
    """Return the project root directory regardless of the working directory."""
    return Path(__file__).resolve().parent.parent.parent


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


def print_section(title: str) -> None:
    """Print a clean, readable section header."""
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)
