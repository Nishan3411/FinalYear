"""Unit tests for CyberVerify AI cybersecurity data parsing, normalization, and validation."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile

from src.cybersecurity.build_corpus import (
    build_cwe_passages,
    build_owasp_passages,
    normalize_cybersecurity_text,
    parse_cwe_weakness_element,
    parse_owasp_markdown_sections,
    segment_text_into_passages,
    split_into_sentences,
)
from src.cybersecurity.collect_cwe import inspect_cwe_xml_catalog
from src.cybersecurity.collect_owasp import validate_owasp_markdown
from src.cybersecurity.explore_corpus import analyze_cybersecurity_corpus
from src.cybersecurity.io_utils import safe_extract_zip


SAMPLE_OWASP_MARKDOWN = """# Transport Layer Security Cheat Sheet

## Introduction

TLS 1.3 and TLS 1.2 must be enabled on port 443. Do not use SSL 3.0 or TLS 1.0.

```attack
GET /exploit HTTP/1.1
```

## Cipher Suites

Use AES-256-GCM or ChaCha20-Poly1305.

```nginx
ssl_protocols TLSv1.2 TLSv1.3;
```
"""

SAMPLE_CWE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<Weakness_Catalog Name="CWE" Version="5.0" Date="2026-10-28" xmlns="http://cwe.mitre.org/cwe-8" xmlns:xhtml="http://www.w3.org/1999/xhtml">
  <Weaknesses>
    <Weakness ID="89" Name="Improper Neutralization of Special Elements used in an SQL Command" Abstraction="Base" Structure="Simple" Status="Stable">
      <Description>The product constructs an SQL command using externally-influenced input without neutralizing special elements.</Description>
      <Extended_Description>
        <xhtml:p>Without parameterized queries, attackers can alter SQL query logic.</xhtml:p>
      </Extended_Description>
      <Applicable_Platforms>
        <Language Name="SQL" Prevalence="Often"/>
      </Applicable_Platforms>
      <Common_Consequences>
        <Consequence>
          <Scope>Confidentiality</Scope>
          <Impact>Read Application Data</Impact>
          <Note>Unauthorized database disclosure.</Note>
        </Consequence>
      </Common_Consequences>
      <Potential_Mitigations>
        <Mitigation>
          <Phase>Implementation</Phase>
          <Description>Use parameterized queries or prepared statements.</Description>
          <Effectiveness>High</Effectiveness>
        </Mitigation>
      </Potential_Mitigations>
      <References>
        <Reference External_Reference_ID="REF-1"/>
      </References>
    </Weakness>
    <Weakness ID="9999" Name="Legacy Deprecated Weakness" Abstraction="Variant" Structure="Simple" Status="Deprecated">
      <Description>Should be skipped.</Description>
    </Weakness>
  </Weaknesses>
  <External_References>
    <External_Reference Reference_ID="REF-1">
      <Title>OWASP SQL Injection Prevention Cheat Sheet</Title>
      <URL>https://cheatsheetseries.owasp.org/cheatsheets/SQL_Injection_Prevention_Cheat_Sheet.html</URL>
    </External_Reference>
  </External_References>
</Weakness_Catalog>
"""


class TestCybersecurityNormalizationAndSegmentation(unittest.TestCase):
    """Tests for conservative cybersecurity text normalization and passage segmentation."""

    def test_preserves_technical_identifiers_protocols_ports_negation_and_crypto(self) -> None:
        raw = (
            "  CVE-2024-47833   and\u00a0CWE-1004: Do not allow SSLv3 or TLS 1.0 on port 443/8443; "
            "require TLS 1.3 with AES-256-GCM and Argon2id (not SHA-1).  "
        )
        normalized = normalize_cybersecurity_text(raw)
        for expected in (
            "CVE-2024-47833",
            "CWE-1004",
            "Do not",
            "SSLv3",
            "TLS 1.0",
            "443/8443",
            "TLS 1.3",
            "AES-256-GCM",
            "Argon2id",
            "not SHA-1",
        ):
            self.assertIn(expected, normalized)
        self.assertNotIn("  ", normalized)
        self.assertNotIn("\u00a0", normalized)

    def test_sentence_splitter_respects_versions_and_abbreviations(self) -> None:
        text = (
            "Configure TLS 1.3 and HTTP/2 on port 443. "
            "Avoid weak ciphers e.g. RC4 or 3DES! "
            "Verify CWE-327 mitigations."
        )
        sentences = split_into_sentences(text)
        self.assertEqual(len(sentences), 3)
        self.assertIn("TLS 1.3", sentences[0])
        self.assertIn("e.g. RC4", sentences[1])

    def test_segment_text_splits_oversized_paragraphs_at_sentence_boundaries(self) -> None:
        sentences = [
            f"Control requirement {idx} mandates TLS 1.3 certificate validation and strict hostname checks."
            for idx in range(25)
        ]
        oversized = " ".join(sentences)
        passages = segment_text_into_passages(
            [oversized], min_chars=100, target_chars=400, max_chars=550
        )
        self.assertGreater(len(passages), 1)
        for passage in passages:
            self.assertLessEqual(len(passage), 550)
            self.assertTrue(passage.endswith("."))


class TestOwaspAndCweParsing(unittest.TestCase):
    """Tests for OWASP Markdown parsing, CWE XML parsing, and deterministic IDs."""

    def test_owasp_markdown_parsing_extracts_sections_and_skips_attack_blocks(self) -> None:
        issues = validate_owasp_markdown(SAMPLE_OWASP_MARKDOWN, "TLS.md")
        self.assertEqual(issues, [])

        title, sections = parse_owasp_markdown_sections(SAMPLE_OWASP_MARKDOWN, "Fallback")
        self.assertEqual(title, "Transport Layer Security Cheat Sheet")
        section_names = [sec["section"] for sec in sections]
        self.assertEqual(section_names, ["Introduction", "Cipher Suites"])

        intro_text = " ".join(sections[0]["paragraphs"])
        self.assertIn("TLS 1.3", intro_text)
        self.assertNotIn("/exploit", intro_text)

        cipher_text = " ".join(sections[1]["paragraphs"])
        self.assertIn("AES-256-GCM", cipher_text)
        self.assertIn("ssl_protocols TLSv1.2 TLSv1.3", cipher_text)

    def test_cwe_xml_parsing_and_deprecated_filtering(self) -> None:
        root = ET.fromstring(SAMPLE_CWE_XML)
        ext_refs = {
            "REF-1": {
                "title": "OWASP SQL Injection Prevention Cheat Sheet",
                "url": "https://cheatsheetseries.owasp.org/cheatsheets/SQL_Injection_Prevention_Cheat_Sheet.html",
            }
        }
        weaknesses = [
            elem
            for child in root
            if child.tag.endswith("Weaknesses")
            for elem in child
            if elem.tag.endswith("Weakness")
        ]
        self.assertEqual(len(weaknesses), 2)

        parsed_active = parse_cwe_weakness_element(weaknesses[0], ext_refs)
        parsed_deprecated = parse_cwe_weakness_element(weaknesses[1], ext_refs)

        self.assertIsNotNone(parsed_active)
        assert parsed_active is not None
        self.assertEqual(parsed_active["cwe_id"], "CWE-89")
        self.assertEqual(parsed_active["category"], "SQL Injection")
        self.assertIn("parameterized queries", parsed_active["potential_mitigations"][0])
        self.assertIn("Confidentiality", parsed_active["common_consequences"][0])
        self.assertIn("OWASP SQL Injection", parsed_active["references"][0])
        self.assertIsNone(parsed_deprecated)

    def test_deterministic_doc_ids_across_repeated_builds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            owasp_file = root / "cheatsheets" / "TLS.md"
            owasp_file.parent.mkdir(parents=True)
            owasp_file.write_text(SAMPLE_OWASP_MARKDOWN, encoding="utf-8")

            owasp_manifest_path = root / "owasp_manifest.json"
            owasp_manifest_path.write_text(
                json.dumps(
                    {
                        "commit_sha": "abc123def456",
                        "collected_at": "2026-12-14T00:00:00Z",
                        "files": [
                            {
                                "slug": "Transport_Layer_Security_Cheat_Sheet",
                                "category": "Transport Layer Security",
                                "web_url": "https://cheatsheetseries.owasp.org/cheatsheets/Transport_Layer_Security_Cheat_Sheet.html",
                                "local_path": "cheatsheets/TLS.md",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            cwe_xml_path = root / "cwe.xml"
            cwe_xml_path.write_text(SAMPLE_CWE_XML, encoding="utf-8")
            cwe_info = inspect_cwe_xml_catalog(cwe_xml_path)
            self.assertEqual(cwe_info["weakness_count"], 2)
            self.assertEqual(cwe_info["active_weakness_count"], 1)

            cwe_manifest_path = root / "cwe_manifest.json"
            cwe_manifest_path.write_text(
                json.dumps(
                    {
                        "cwe_version": "5.0",
                        "cwe_release_date": "2026-10-28",
                        "collected_at": "2026-12-14T00:00:00Z",
                        "xml_path": "cwe.xml",
                    }
                ),
                encoding="utf-8",
            )

            owasp_run1, _ = build_owasp_passages(owasp_manifest_path, root)
            owasp_run2, _ = build_owasp_passages(owasp_manifest_path, root)
            cwe_run1, _ = build_cwe_passages(cwe_manifest_path, root)
            cwe_run2, _ = build_cwe_passages(cwe_manifest_path, root)

            self.assertEqual([r["doc_id"] for r in owasp_run1], [r["doc_id"] for r in owasp_run2])
            self.assertEqual([r["doc_id"] for r in cwe_run1], [r["doc_id"] for r in cwe_run2])
            self.assertTrue(owasp_run1[0]["doc_id"].startswith("owasp::Transport_Layer_Security_Cheat_Sheet::p"))
            self.assertTrue(cwe_run1[0]["doc_id"].startswith("cwe::CWE-89::p"))

            report = analyze_cybersecurity_corpus(owasp_run1 + cwe_run1)
            self.assertEqual(report["duplicate_passages"]["duplicate_doc_id_count"], 0)
            self.assertEqual(report["missing_source_references_count"], 0)
            self.assertEqual(report["empty_passages_count"], 0)
            self.assertEqual(report["invalid_records_count"], 0)


class TestSafeArchiveExtraction(unittest.TestCase):
    """Tests for ZIP path-traversal protection."""

    def test_safe_extract_zip_blocks_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            zip_path = tmp_path / "malicious.zip"
            with zipfile.ZipFile(zip_path, "w") as archive:
                archive.writestr("../escape.txt", "bad")

            with self.assertRaises(ValueError):
                safe_extract_zip(zip_path, tmp_path / "out")


if __name__ == "__main__":
    unittest.main()
