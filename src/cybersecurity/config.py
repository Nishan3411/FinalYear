"""CyberVerify AI configuration and authoritative source definitions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.explore_dataset import get_project_root


PROJECT_NAME = "CyberVerify AI"
RESEARCH_TITLE = (
    "Evidence-Based Cybersecurity Claim Verification Using NLP and "
    "Transformer-Based Evidence Retrieval"
)

VERDICT_LABELS: tuple[str, ...] = ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO")

OWASP_WEBSITE_URL = "https://cheatsheetseries.owasp.org/"
OWASP_REPO_URL = "https://github.com/OWASP/CheatSheetSeries"
OWASP_API_BASE = "https://api.github.com/repos/OWASP/CheatSheetSeries"
OWASP_RAW_URL_TEMPLATE = (
    "https://raw.githubusercontent.com/OWASP/CheatSheetSeries/{commit_sha}/cheatsheets/{filename}"
)
OWASP_WEB_URL_TEMPLATE = "https://cheatsheetseries.owasp.org/cheatsheets/{slug}.html"
OWASP_LICENSE = "CC-BY-SA-4.0 (Creative Commons Attribution-ShareAlike 4.0 International)"

CWE_WEBSITE_URL = "https://cwe.mitre.org/"
CWE_DOWNLOADS_PAGE_URL = "https://cwe.mitre.org/data/downloads.html"
CWE_DOWNLOAD_URL = "https://cwe.mitre.org/data/xml/cwec_latest.xml.zip"
CWE_TERMS_URL = "https://cwe.mitre.org/about/termsofuse.html"
CWE_LICENSE = (
    "MITRE CWE Terms of Use (Non-exclusive, royalty-free license for research, "
    "development, and commercial purposes; Copyright © 2006-2026, The MITRE Corporation)"
)

REQUEST_TIMEOUT_SECONDS = 30
MAX_DOWNLOAD_RETRIES = 3
RETRY_BACKOFF_SECONDS = 2.0
MAX_DOWNLOAD_BYTES = 100 * 1024 * 1024  # 100 MB safety ceiling
MAX_EXTRACTED_ARCHIVE_BYTES = 250 * 1024 * 1024  # 250 MB zip-bomb ceiling

MIN_PASSAGE_CHARS = 120
TARGET_PASSAGE_CHARS = 900
MAX_PASSAGE_CHARS = 1500


@dataclass(frozen=True)
class OwaspSheetSpec:
    """Specification for an authoritative OWASP Cheat Sheet document."""

    filename: str
    category: str
    title_override: str | None = None

    @property
    def slug(self) -> str:
        """Return the filename stem used in OWASP web URLs and doc IDs."""
        return self.filename[:-3] if self.filename.endswith(".md") else self.filename

    @property
    def web_url(self) -> str:
        """Return the canonical OWASP Cheat Sheet Series webpage URL."""
        return OWASP_WEB_URL_TEMPLATE.format(slug=self.slug)


OWASP_TARGET_SHEETS: tuple[OwaspSheetSpec, ...] = (
    OwaspSheetSpec("SQL_Injection_Prevention_Cheat_Sheet.md", "SQL Injection"),
    OwaspSheetSpec("Cross_Site_Scripting_Prevention_Cheat_Sheet.md", "Cross-Site Scripting"),
    OwaspSheetSpec("DOM_based_XSS_Prevention_Cheat_Sheet.md", "Cross-Site Scripting"),
    OwaspSheetSpec(
        "Cross-Site_Request_Forgery_Prevention_Cheat_Sheet.md",
        "Cross-Site Request Forgery",
    ),
    OwaspSheetSpec("Authentication_Cheat_Sheet.md", "Authentication"),
    OwaspSheetSpec("Multifactor_Authentication_Cheat_Sheet.md", "Authentication"),
    OwaspSheetSpec("Password_Storage_Cheat_Sheet.md", "Password Storage"),
    OwaspSheetSpec("Session_Management_Cheat_Sheet.md", "Session Management"),
    OwaspSheetSpec("Cryptographic_Storage_Cheat_Sheet.md", "Cryptographic Storage"),
    OwaspSheetSpec("Transport_Layer_Security_Cheat_Sheet.md", "Transport Layer Security"),
    OwaspSheetSpec(
        "HTTP_Strict_Transport_Security_Cheat_Sheet.md",
        "Transport Layer Security",
    ),
    OwaspSheetSpec("Authorization_Cheat_Sheet.md", "Access Control"),
    OwaspSheetSpec(
        "Insecure_Direct_Object_Reference_Prevention_Cheat_Sheet.md",
        "Access Control",
    ),
    OwaspSheetSpec("File_Upload_Cheat_Sheet.md", "File Upload Security"),
    OwaspSheetSpec("REST_Security_Cheat_Sheet.md", "API Security"),
    OwaspSheetSpec("GraphQL_Cheat_Sheet.md", "API Security"),
    OwaspSheetSpec("JSON_Web_Token_Cheat_Sheet.md", "API Security"),
    OwaspSheetSpec(
        "Server_Side_Request_Forgery_Prevention_Cheat_Sheet.md",
        "Server-Side Request Forgery",
    ),
    OwaspSheetSpec("Input_Validation_Cheat_Sheet.md", "Input Validation"),
    OwaspSheetSpec("Logging_Cheat_Sheet.md", "Logging"),
    OwaspSheetSpec(
        "Mobile_Application_Security_Cheat_Sheet.md",
        "Mobile Application Security",
    ),
    OwaspSheetSpec("Secure_Cloud_Architecture_Cheat_Sheet.md", "Cloud Security"),
    OwaspSheetSpec("Cloud_Secrets_Management_Cheat_Sheet.md", "Cloud Security"),
)


@dataclass(frozen=True)
class CyberPaths:
    """Resolved filesystem paths for CyberVerify AI data and outputs."""

    project_root: Path
    raw_owasp_dir: Path
    raw_cwe_dir: Path
    processed_dir: Path
    outputs_dir: Path

    @classmethod
    def from_project_root(cls, project_root: Path | None = None) -> CyberPaths:
        """Build `CyberPaths` relative to the repository root."""
        root = project_root if project_root is not None else get_project_root()
        return cls(
            project_root=root,
            raw_owasp_dir=root / "data" / "raw" / "cybersecurity" / "owasp",
            raw_cwe_dir=root / "data" / "raw" / "cybersecurity" / "cwe",
            processed_dir=root / "data" / "processed" / "cybersecurity",
            outputs_dir=root / "outputs" / "cybersecurity",
        )

    def ensure_directories(self) -> None:
        """Create all cybersecurity data and output directories if absent."""
        for directory in (
            self.raw_owasp_dir,
            self.raw_cwe_dir,
            self.processed_dir,
            self.outputs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
