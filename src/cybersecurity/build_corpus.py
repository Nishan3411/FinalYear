"""Build the unified CyberVerify AI JSONL evidence corpus from OWASP and MITRE CWE."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from typing import Any
import xml.etree.ElementTree as ET

from src.cybersecurity.config import (
    CWE_LICENSE,
    MAX_PASSAGE_CHARS,
    MIN_PASSAGE_CHARS,
    OWASP_LICENSE,
    TARGET_PASSAGE_CHARS,
    CyberPaths,
)
from src.cybersecurity.io_utils import utc_now_iso
from src.preprocessing.text_utils import (
    build_searchable_text,
    normalize_scientific_text,
    write_json,
    write_jsonl,
)


_NBSP_AND_ZW_PATTERN = re.compile(r"[\u00a0\u200b\u200c\u200d\ufeff]")
_HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_MD_LINK_PATTERN = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_MD_IMAGE_PATTERN = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
_HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
_CWE_ID_PATTERN = re.compile(r"\bCWE-\d+\b", re.IGNORECASE)
_CVE_ID_PATTERN = re.compile(r"\bCVE-\d{4}-\d{4,}\b", re.IGNORECASE)
_PROTOCOL_OR_STANDARD_PATTERN = re.compile(
    r"\b(?:TLS\s*1\.[0-3]|SSLv[23]|HTTP/[123](?:\.\d)?|HTTPS|HSTS|CORS|CSRF|XSS|SSRF|XXE|"
    r"SQLi|JWT|JWE|JWS|OAuth\s*2(?:\.0)?|OIDC|SAML(?:\s*2\.0)?|MFA|FIDO2|WebAuthn|"
    r"AES(?:-\d{3})?(?:-(?:GCM|CBC|CTR))?|RSA(?:-\d{3,4})?|ECDSA|Ed25519|"
    r"SHA-(?:1|256|384|512)|SHA3-\d{3}|HMAC|PBKDF2|Argon2(?:id|i|d)?|bcrypt|scrypt|"
    r"CSP|HttpOnly|SameSite|OWASP|NIST|MITRE)\b",
    re.IGNORECASE,
)

# Sentence boundary splitter that avoids splitting after common abbreviations,
# decimal numbers (e.g., TLS 1.3), or URLs.
_SENTENCE_SPLIT_PATTERN = re.compile(
    r"(?<=[.!?])(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bvs\.)(?<!\bDr\.)(?<!\bMr\.)(?<!\bv\d\.)"
    r"\s+(?=[A-Z0-9\"'(\[])"
)


def normalize_cybersecurity_text(text: str) -> str:
    """Apply conservative whitespace normalization tailored for cybersecurity text.

    Preserves technical terminology, CWE/CVE identifiers, protocol names,
    version numbers, port numbers, negation words, cryptographic algorithms,
    and punctuation while normalizing non-breaking/zero-width spaces and
    collapsing repeated whitespace.
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected str for normalization, got {type(text).__name__}")
    cleaned = _NBSP_AND_ZW_PATTERN.sub(" ", text)
    return normalize_scientific_text(cleaned)


def clean_markdown_inline(text: str) -> str:
    """Clean Markdown formatting while preserving technical identifiers and terms."""
    cleaned = _MD_IMAGE_PATTERN.sub(lambda m: m.group(1) or "", text)
    cleaned = _MD_LINK_PATTERN.sub(r"\1", cleaned)
    cleaned = cleaned.replace("`", "")
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"__([^_]+)__", r"\1", cleaned)
    cleaned = _HTML_TAG_PATTERN.sub(" ", cleaned)
    return normalize_cybersecurity_text(cleaned)


def split_into_sentences(text: str) -> list[str]:
    """Split text into sentences conservatively without breaking version numbers."""
    normalized = normalize_cybersecurity_text(text)
    if not normalized:
        return []
    parts = [part.strip() for part in _SENTENCE_SPLIT_PATTERN.split(normalized) if part.strip()]
    return parts if parts else [normalized]


def segment_text_into_passages(
    paragraphs: list[str],
    *,
    min_chars: int = MIN_PASSAGE_CHARS,
    target_chars: int = TARGET_PASSAGE_CHARS,
    max_chars: int = MAX_PASSAGE_CHARS,
) -> list[str]:
    """Segment a sequence of paragraphs into coherent, bounded evidence passages.

    Groups short paragraphs up to `target_chars`, splits oversized paragraphs on
    sentence boundaries with 1-sentence overlap when needed, and merges tiny
    trailing segments into the preceding passage when within `max_chars`.
    """
    cleaned_paragraphs = [
        normalize_cybersecurity_text(p) for p in paragraphs if isinstance(p, str) and p.strip()
    ]
    if not cleaned_paragraphs:
        return []

    passages: list[str] = []
    buffer: list[str] = []
    buffer_len = 0

    def _flush_buffer() -> None:
        nonlocal buffer, buffer_len
        if buffer:
            passages.append("\n\n".join(buffer))
            buffer = []
            buffer_len = 0

    for para in cleaned_paragraphs:
        if len(para) <= max_chars:
            projected = buffer_len + len(para) + (2 if buffer else 0)
            if buffer and projected > target_chars and buffer_len >= min_chars:
                _flush_buffer()
            buffer.append(para)
            buffer_len += len(para) + (2 if len(buffer) > 1 else 0)
            continue

        _flush_buffer()
        sentences = split_into_sentences(para)
        sent_chunk: list[str] = []
        sent_len = 0
        for sentence in sentences:
            if len(sentence) > max_chars:
                if sent_chunk:
                    passages.append(" ".join(sent_chunk))
                    sent_chunk = []
                    sent_len = 0
                # Hard-wrap an extraordinarily long non-sentence token stream on word boundaries.
                words = sentence.split(" ")
                word_buf: list[str] = []
                word_len = 0
                for word in words:
                    if word_buf and word_len + 1 + len(word) > max_chars:
                        passages.append(" ".join(word_buf))
                        word_buf = [word]
                        word_len = len(word)
                    else:
                        word_buf.append(word)
                        word_len += len(word) + (1 if len(word_buf) > 1 else 0)
                if word_buf:
                    passages.append(" ".join(word_buf))
                continue

            projected_sent = sent_len + len(sentence) + (1 if sent_chunk else 0)
            if sent_chunk and projected_sent > max_chars:
                passages.append(" ".join(sent_chunk))
                overlap = [sent_chunk[-1]] if len(sent_chunk[-1]) < max_chars // 2 else []
                sent_chunk = [*overlap, sentence]
                sent_len = sum(len(s) for s in sent_chunk) + max(0, len(sent_chunk) - 1)
            else:
                sent_chunk.append(sentence)
                sent_len = projected_sent
        if sent_chunk:
            passages.append(" ".join(sent_chunk))

    _flush_buffer()

    if len(passages) >= 2 and len(passages[-1]) < min_chars:
        merged = f"{passages[-2]}\n\n{passages[-1]}"
        if len(merged) <= max_chars:
            passages[-2] = merged
            passages.pop()

    return passages


def extract_cybersecurity_keywords(
    text: str,
    *,
    category: str,
    cwe_id: str | None = None,
    extra_keywords: list[str] | None = None,
) -> list[str]:
    """Extract deterministic technical keywords, identifiers, and category tags."""
    keywords: list[str] = []
    seen: set[str] = set()

    def _add(item: str) -> None:
        cleaned = normalize_cybersecurity_text(item)
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            keywords.append(cleaned)

    _add(category)
    if cwe_id:
        _add(cwe_id.upper())
    if extra_keywords:
        for item in extra_keywords:
            _add(item)

    for match in _CWE_ID_PATTERN.findall(text):
        _add(match.upper())
    for match in _CVE_ID_PATTERN.findall(text):
        _add(match.upper())
    for match in _PROTOCOL_OR_STANDARD_PATTERN.findall(text):
        _add(match)

    return keywords[:25]


def _make_record(
    *,
    doc_id: str,
    parent_doc_id: str,
    source: str,
    source_version: str,
    source_url: str,
    title: str,
    category: str,
    section: str,
    original_text: str,
    license_str: str,
    collected_at: str,
    cwe_id: str | None = None,
    extra_keywords: list[str] | None = None,
) -> dict[str, Any]:
    """Construct a validated unified evidence corpus record."""
    normalized = normalize_cybersecurity_text(clean_markdown_inline(original_text))
    normalized_title = normalize_cybersecurity_text(title)
    normalized_section = normalize_cybersecurity_text(section)
    searchable = build_searchable_text(
        normalized_title,
        [normalized_section, normalized] if normalized_section else [normalized],
    )
    keywords = extract_cybersecurity_keywords(
        f"{normalized_title} {normalized_section} {normalized}",
        category=category,
        cwe_id=cwe_id,
        extra_keywords=extra_keywords,
    )
    return {
        "doc_id": doc_id,
        "parent_doc_id": parent_doc_id,
        "source": source,
        "source_version": source_version,
        "source_url": source_url,
        "title": normalized_title,
        "category": category,
        "section": normalized_section,
        "original_text": original_text.strip(),
        "normalized_text": normalized,
        "searchable_text": searchable,
        "keywords": keywords,
        "cwe_id": cwe_id,
        "license": license_str,
        "collected_at": collected_at,
    }


def parse_owasp_markdown_sections(markdown_text: str, fallback_title: str) -> tuple[str, list[dict[str, Any]]]:
    """Parse an OWASP Cheat Sheet Markdown document into heading-scoped paragraph blocks.

    Skips fenced code blocks marked as attack examples while preserving defensive
    prose, bullet points, Markdown tables, and concise configuration/API lines.
    """
    lines = markdown_text.splitlines()
    title = fallback_title
    heading_stack: list[tuple[int, str]] = []
    sections: list[dict[str, Any]] = []
    current_section = "Overview"
    current_paragraphs: list[str] = []
    paragraph_lines: list[str] = []

    in_code_block = False
    code_lang = ""
    code_lines: list[str] = []

    def _flush_paragraph() -> None:
        nonlocal paragraph_lines
        if paragraph_lines:
            joined = " ".join(part.strip() for part in paragraph_lines if part.strip())
            if joined:
                current_paragraphs.append(joined)
            paragraph_lines = []

    def _flush_section() -> None:
        nonlocal current_paragraphs
        _flush_paragraph()
        if current_paragraphs:
            sections.append({"section": current_section, "paragraphs": current_paragraphs})
            current_paragraphs = []

    for raw_line in lines:
        stripped = raw_line.strip()

        if stripped.startswith("```"):
            if not in_code_block:
                _flush_paragraph()
                in_code_block = True
                code_lang = stripped[3:].strip().lower()
                code_lines = []
            else:
                in_code_block = False
                snippet = "\n".join(line for line in code_lines if line.strip())
                # Keep short non-attack defensive configuration/API examples (<= 8 lines)
                # while avoiding large code dumps or attack-labeled blocks.
                if (
                    snippet
                    and len(code_lines) <= 8
                    and "attack" not in code_lang
                    and "exploit" not in snippet.lower()
                ):
                    prefix = f"Code/configuration example ({code_lang}): " if code_lang else "Example: "
                    current_paragraphs.append(prefix + normalize_cybersecurity_text(snippet))
                code_lines = []
                code_lang = ""
            continue

        if in_code_block:
            code_lines.append(raw_line)
            continue

        heading_match = _HEADING_PATTERN.match(stripped)
        if heading_match:
            level = len(heading_match.group(1))
            heading_text = clean_markdown_inline(heading_match.group(2))
            if level == 1 and title == fallback_title:
                title = heading_text
                continue

            _flush_section()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, heading_text))
            current_section = " > ".join(item[1] for item in heading_stack) or "Overview"
            continue

        if not stripped:
            _flush_paragraph()
            continue

        if re.match(r"^[-*_]{3,}$", stripped):
            _flush_paragraph()
            continue

        # Convert bullet items and table rows into clean paragraph lines.
        if re.match(r"^[-*+]\s+", stripped):
            _flush_paragraph()
            bullet_body = re.sub(r"^[-*+]\s+", "", stripped)
            paragraph_lines.append(bullet_body)
            continue

        if stripped.startswith("|") and stripped.endswith("|"):
            # Skip Markdown table alignment separator rows.
            if re.match(r"^\|[\s:|-]+\|$", stripped):
                continue
            cells = [clean_markdown_inline(cell) for cell in stripped.strip("|").split("|")]
            non_empty = [cell for cell in cells if cell]
            if non_empty:
                _flush_paragraph()
                current_paragraphs.append(" | ".join(non_empty))
            continue

        paragraph_lines.append(stripped)

    _flush_section()
    return title, sections


def build_owasp_passages(
    owasp_manifest_path: Path,
    project_root: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Parse all collected OWASP Cheat Sheets into unified evidence passage records."""
    manifest = json.loads(owasp_manifest_path.read_text(encoding="utf-8"))
    commit_sha = str(manifest["commit_sha"])
    collected_at = str(manifest["collected_at"])
    license_str = str(manifest.get("license") or OWASP_LICENSE)

    records: list[dict[str, Any]] = []
    source_docs_processed = 0
    skipped_docs: list[dict[str, str]] = []

    for file_entry in manifest.get("files", []):
        local_path = project_root / file_entry["local_path"]
        slug = str(file_entry["slug"])
        category = str(file_entry["category"])
        web_url = str(file_entry["web_url"])

        if not local_path.is_file():
            skipped_docs.append({"slug": slug, "reason": "missing raw file"})
            continue

        markdown_text = local_path.read_text(encoding="utf-8")
        if markdown_text.lstrip().startswith("# DEPRECATED:"):
            skipped_docs.append({"slug": slug, "reason": "deprecated sheet"})
            continue

        fallback_title = slug.replace("_", " ")
        title, sections = parse_owasp_markdown_sections(markdown_text, fallback_title)
        parent_doc_id = f"owasp::{slug}"

        passage_counter = 0
        for sec in sections:
            sec_name = sec["section"]
            if sec_name.lower() in {"table of contents", "references", "related articles"}:
                continue
            segmented = segment_text_into_passages(sec["paragraphs"])
            for passage_text in segmented:
                passage_counter += 1
                doc_id = f"{parent_doc_id}::p{passage_counter:04d}"
                contextual_text = (
                    f"{sec_name}: {passage_text}"
                    if len(passage_text) < 200 and not passage_text.startswith(sec_name)
                    else passage_text
                )
                records.append(
                    _make_record(
                        doc_id=doc_id,
                        parent_doc_id=parent_doc_id,
                        source="owasp_cheatsheet_series",
                        source_version=f"git:{commit_sha}",
                        source_url=web_url,
                        title=title,
                        category=category,
                        section=sec_name,
                        original_text=contextual_text,
                        license_str=license_str,
                        collected_at=collected_at,
                        cwe_id=None,
                    )
                )

        if passage_counter > 0:
            source_docs_processed += 1
        else:
            skipped_docs.append({"slug": slug, "reason": "no extractable passages"})

    stats = {
        "source": "owasp_cheatsheet_series",
        "source_docs_processed": source_docs_processed,
        "passages_created": len(records),
        "skipped_docs": skipped_docs,
    }
    return records, stats


def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _xml_text(element: ET.Element | None) -> str:
    if element is None:
        return ""
    return normalize_cybersecurity_text("".join(element.itertext()))


def _extract_xhtml_blocks(element: ET.Element | None) -> list[str]:
    """Extract paragraph/list blocks from CWE structured XHTML elements cleanly."""
    if element is None:
        return []
    blocks: list[str] = []
    # Check for direct p/li/div children; fallback to full itertext if flat.
    block_tags = {"p", "li", "div"}
    has_block_children = any(_strip_ns(child.tag) in block_tags for child in element.iter() if child is not element)
    if not has_block_children:
        flat = _xml_text(element)
        return [flat] if flat else []

    for child in element:
        tag = _strip_ns(child.tag)
        if tag in {"ul", "ol"}:
            for item in child:
                item_text = _xml_text(item)
                if item_text:
                    blocks.append(item_text)
        else:
            text = _xml_text(child)
            if text:
                blocks.append(text)
    if not blocks:
        flat = _xml_text(element)
        if flat:
            blocks.append(flat)
    return blocks


def classify_cwe_category(name: str, description: str, raw_id: str) -> str:
    """Assign a high-level cybersecurity category to a CWE weakness."""
    combined = f"{name} {description}".lower()
    if raw_id in {"89", "564", "943"} or "sql injection" in combined or "sql command" in combined:
        return "SQL Injection"
    if raw_id in {"79", "80", "81", "83", "84", "85", "86", "87"} or "cross-site scripting" in combined or "xss" in combined:
        return "Cross-Site Scripting"
    if raw_id == "352" or "cross-site request forgery" in combined or "csrf" in combined:
        return "Cross-Site Request Forgery"
    if raw_id == "918" or "server-side request forgery" in combined or "ssrf" in combined:
        return "Server-Side Request Forgery"
    if raw_id in {"256", "257", "522", "916"} or "password" in combined:
        return "Password Storage"
    if raw_id in {"384", "613", "614", "1004"} or "session" in combined or "httponly" in combined:
        return "Session Management"
    if raw_id in {"287", "259", "290", "294", "306", "307", "798"} or "authentication" in combined or "credential" in combined:
        return "Authentication"
    if raw_id in {"295", "319", "523"} or "tls" in combined or "ssl" in combined or "certificate" in combined or "cleartext transmission" in combined:
        return "Transport Layer Security"
    if raw_id in {"310", "311", "312", "326", "327", "328", "330", "338"} or "cryptograph" in combined or "encryption" in combined or "cipher" in combined or "random" in combined:
        return "Cryptographic Storage"
    if raw_id in {"284", "285", "639", "732", "862", "863"} or "access control" in combined or "authorization" in combined or "privilege" in combined or "permission" in combined:
        return "Access Control"
    if raw_id == "434" or "file upload" in combined or "unrestricted upload" in combined:
        return "File Upload Security"
    if raw_id in {"117", "532", "778"} or "log " in combined or "logging" in combined or "audit" in combined:
        return "Logging"
    if raw_id in {"20", "22", "74", "77", "78", "94", "611"} or "input validation" in combined or "neutralization" in combined or "injection" in combined or "path traversal" in combined:
        return "Input Validation"
    if "cloud" in combined or "container" in combined:
        return "Cloud Security"
    if "mobile" in combined or "android" in combined or "ios" in combined:
        return "Mobile Application Security"
    if "api" in combined or "rest" in combined or "graphql" in combined:
        return "API Security"
    if any(term in combined for term in ("buffer", "memory", "out-of-bounds", "use after free", "null pointer", "integer overflow", "race condition")):
        return "Memory & Resource Safety"
    return "Software & System Weakness"


def parse_cwe_weakness_element(
    weakness_elem: ET.Element,
    external_refs: dict[str, dict[str, str]],
) -> dict[str, Any] | None:
    """Parse a single MITRE CWE `<Weakness>` element into structured fields."""
    status = weakness_elem.attrib.get("Status", "")
    if status in {"Deprecated", "Obsolete"}:
        return None

    raw_id = weakness_elem.attrib.get("ID", "").strip()
    name = normalize_cybersecurity_text(weakness_elem.attrib.get("Name", ""))
    if not raw_id or not name:
        return None

    cwe_id = f"CWE-{raw_id}"
    abstraction = weakness_elem.attrib.get("Abstraction", "")

    description = ""
    extended_parts: list[str] = []
    background_parts: list[str] = []
    mitigation_parts: list[str] = []
    consequence_parts: list[str] = []
    platforms: list[str] = []
    related_cwes: list[str] = []
    references: list[str] = []

    for child in weakness_elem:
        tag = _strip_ns(child.tag)
        if tag == "Description":
            description = _xml_text(child)
        elif tag == "Extended_Description":
            extended_parts.extend(_extract_xhtml_blocks(child))
        elif tag == "Background_Details":
            for bg in child:
                background_parts.extend(_extract_xhtml_blocks(bg))
        elif tag == "Potential_Mitigations":
            for mit in child:
                if _strip_ns(mit.tag) != "Mitigation":
                    continue
                phases = [_xml_text(sub) for sub in mit if _strip_ns(sub.tag) == "Phase" and _xml_text(sub)]
                desc_blocks = []
                eff = ""
                eff_notes = ""
                for sub in mit:
                    sub_tag = _strip_ns(sub.tag)
                    if sub_tag == "Description":
                        desc_blocks.extend(_extract_xhtml_blocks(sub))
                    elif sub_tag == "Effectiveness":
                        eff = _xml_text(sub)
                    elif sub_tag == "Effectiveness_Notes":
                        eff_notes = _xml_text(sub)
                desc_text = " ".join(desc_blocks).strip()
                if desc_text:
                    prefix_bits = []
                    if phases:
                        prefix_bits.append(f"Phase: {', '.join(phases)}")
                    if eff:
                        prefix_bits.append(f"Effectiveness: {eff}")
                    prefix = f"[{' | '.join(prefix_bits)}] " if prefix_bits else ""
                    suffix = f" Note: {eff_notes}" if eff_notes else ""
                    mitigation_parts.append(f"{prefix}{desc_text}{suffix}")
        elif tag == "Common_Consequences":
            for cons in child:
                if _strip_ns(cons.tag) != "Consequence":
                    continue
                scopes = [_xml_text(sub) for sub in cons if _strip_ns(sub.tag) == "Scope" and _xml_text(sub)]
                impacts = [_xml_text(sub) for sub in cons if _strip_ns(sub.tag) == "Impact" and _xml_text(sub)]
                note = ""
                for sub in cons:
                    if _strip_ns(sub.tag) == "Note":
                        note = _xml_text(sub)
                summary_bits = []
                if scopes:
                    summary_bits.append(f"Scope: {', '.join(scopes)}")
                if impacts:
                    summary_bits.append(f"Impact: {', '.join(impacts)}")
                if note:
                    summary_bits.append(f"Detail: {note}")
                if summary_bits:
                    consequence_parts.append(" | ".join(summary_bits))
        elif tag == "Applicable_Platforms":
            for plat in child:
                plat_tag = _strip_ns(plat.tag)
                label = plat.attrib.get("Name") or plat.attrib.get("Class") or ""
                prev = plat.attrib.get("Prevalence", "")
                if label:
                    platforms.append(
                        f"{plat_tag}: {label} ({prev})" if prev else f"{plat_tag}: {label}"
                    )
        elif tag == "Related_Weaknesses":
            for rel in child:
                rel_id = rel.attrib.get("CWE_ID", "").strip()
                nature = rel.attrib.get("Nature", "").strip()
                if rel_id:
                    related_cwes.append(f"{nature} CWE-{rel_id}" if nature else f"CWE-{rel_id}")
        elif tag == "References":
            for ref in child:
                ref_id = ref.attrib.get("External_Reference_ID", "").strip()
                ext = external_refs.get(ref_id)
                if ext:
                    ref_text = ext["title"]
                    if ext.get("url"):
                        ref_text = f"{ref_text} ({ext['url']})"
                    references.append(ref_text)

    if not description:
        return None

    category = classify_cwe_category(name, description, raw_id)
    return {
        "raw_id": raw_id,
        "cwe_id": cwe_id,
        "name": name,
        "abstraction": abstraction,
        "status": status,
        "category": category,
        "source_url": f"https://cwe.mitre.org/data/definitions/{raw_id}.html",
        "description": description,
        "extended_description": extended_parts,
        "background_details": background_parts,
        "potential_mitigations": mitigation_parts,
        "common_consequences": consequence_parts,
        "applicable_platforms": platforms,
        "related_weaknesses": related_cwes,
        "references": references,
    }


def _load_cwe_external_references(root: ET.Element) -> dict[str, dict[str, str]]:
    refs: dict[str, dict[str, str]] = {}
    for child in root:
        if _strip_ns(child.tag) == "External_References":
            for ref_elem in child:
                if _strip_ns(ref_elem.tag) != "External_Reference":
                    continue
                ref_id = ref_elem.attrib.get("Reference_ID", "").strip()
                if not ref_id:
                    continue
                title = ""
                url = ""
                for sub in ref_elem:
                    sub_tag = _strip_ns(sub.tag)
                    if sub_tag == "Title":
                        title = _xml_text(sub)
                    elif sub_tag == "URL":
                        url = _xml_text(sub)
                if title or url:
                    refs[ref_id] = {"title": title or ref_id, "url": url}
    return refs


def build_cwe_passages(
    cwe_manifest_path: Path,
    project_root: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Parse the collected MITRE CWE XML catalog into unified evidence passages."""
    manifest = json.loads(cwe_manifest_path.read_text(encoding="utf-8"))
    xml_path = project_root / manifest["xml_path"]
    if not xml_path.is_file():
        raise FileNotFoundError(f"CWE XML file not found: {xml_path}")

    cwe_version = str(manifest.get("cwe_version") or "unknown")
    cwe_release_date = str(manifest.get("cwe_release_date") or "")
    source_version = f"CWE v{cwe_version} ({cwe_release_date})" if cwe_release_date else f"CWE v{cwe_version}"
    collected_at = str(manifest["collected_at"])
    license_str = str(manifest.get("license") or CWE_LICENSE)

    tree = ET.parse(xml_path)
    root = tree.getroot()
    external_refs = _load_cwe_external_references(root)

    records: list[dict[str, Any]] = []
    weaknesses_processed = 0
    skipped_deprecated_or_empty = 0

    for child in root:
        if _strip_ns(child.tag) != "Weaknesses":
            continue
        for weakness_elem in child:
            if _strip_ns(weakness_elem.tag) != "Weakness":
                continue
            parsed = parse_cwe_weakness_element(weakness_elem, external_refs)
            if parsed is None:
                skipped_deprecated_or_empty += 1
                continue

            weaknesses_processed += 1
            cwe_id = parsed["cwe_id"]
            parent_doc_id = f"cwe::{cwe_id}"
            title = f"{cwe_id}: {parsed['name']}"
            extra_kw = [cwe_id, parsed["name"]]
            if parsed["abstraction"]:
                extra_kw.append(f"Abstraction:{parsed['abstraction']}")

            sections_to_emit: list[tuple[str, list[str]]] = []

            overview_paragraphs = [f"{title} — {parsed['description']}"]
            overview_paragraphs.extend(parsed["extended_description"])
            overview_paragraphs.extend(parsed["background_details"])
            sections_to_emit.append(("Description and Extended Description", overview_paragraphs))

            if parsed["potential_mitigations"]:
                sections_to_emit.append(
                    ("Potential Mitigations", parsed["potential_mitigations"])
                )

            if parsed["common_consequences"]:
                sections_to_emit.append(
                    ("Common Consequences", parsed["common_consequences"])
                )

            meta_paragraphs: list[str] = []
            if parsed["applicable_platforms"]:
                meta_paragraphs.append(
                    "Applicable Platforms: " + "; ".join(parsed["applicable_platforms"][:15])
                )
            if parsed["related_weaknesses"]:
                meta_paragraphs.append(
                    "Related Weaknesses: " + "; ".join(parsed["related_weaknesses"][:15])
                )
            if parsed["references"]:
                meta_paragraphs.append(
                    "Authoritative References: " + "; ".join(parsed["references"][:8])
                )
            if meta_paragraphs:
                sections_to_emit.append(
                    ("Applicable Platforms and References", meta_paragraphs)
                )

            passage_counter = 0
            for section_name, paragraphs in sections_to_emit:
                for passage_text in segment_text_into_passages(paragraphs):
                    passage_counter += 1
                    doc_id = f"{parent_doc_id}::p{passage_counter:04d}"
                    contextual_text = (
                        passage_text
                        if passage_text.startswith(title)
                        else f"{title} ({section_name}) — {passage_text}"
                    )
                    records.append(
                        _make_record(
                            doc_id=doc_id,
                            parent_doc_id=parent_doc_id,
                            source="mitre_cwe",
                            source_version=source_version,
                            source_url=parsed["source_url"],
                            title=title,
                            category=parsed["category"],
                            section=section_name,
                            original_text=contextual_text,
                            license_str=license_str,
                            collected_at=collected_at,
                            cwe_id=cwe_id,
                            extra_keywords=extra_kw,
                        )
                    )

    stats = {
        "source": "mitre_cwe",
        "source_docs_processed": weaknesses_processed,
        "skipped_deprecated_or_empty": skipped_deprecated_or_empty,
        "passages_created": len(records),
    }
    return records, stats


def build_cybersecurity_corpus(paths: CyberPaths | None = None) -> dict[str, Any]:
    """Build the unified cybersecurity evidence corpus, source manifest, and summary."""
    resolved_paths = paths if paths is not None else CyberPaths.from_project_root()
    resolved_paths.ensure_directories()

    owasp_manifest_path = resolved_paths.raw_owasp_dir / "owasp_manifest.json"
    cwe_manifest_path = resolved_paths.raw_cwe_dir / "cwe_manifest.json"

    if not owasp_manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing OWASP manifest at {owasp_manifest_path}. Run collect_owasp.py first."
        )
    if not cwe_manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing MITRE CWE manifest at {cwe_manifest_path}. Run collect_cwe.py first."
        )

    owasp_records, owasp_stats = build_owasp_passages(
        owasp_manifest_path, resolved_paths.project_root
    )
    cwe_records, cwe_stats = build_cwe_passages(
        cwe_manifest_path, resolved_paths.project_root
    )

    all_records = owasp_records + cwe_records
    corpus_path = resolved_paths.processed_dir / "corpus.jsonl"
    manifest_path = resolved_paths.processed_dir / "source_manifest.json"
    summary_path = resolved_paths.processed_dir / "corpus_summary.json"

    written_count = write_jsonl(all_records, corpus_path)

    owasp_manifest = json.loads(owasp_manifest_path.read_text(encoding="utf-8"))
    cwe_manifest = json.loads(cwe_manifest_path.read_text(encoding="utf-8"))

    source_manifest: dict[str, Any] = {
        "generated_at": utc_now_iso(),
        "sources": {
            "owasp_cheatsheet_series": {
                "source_name": owasp_manifest["source_name"],
                "website_url": owasp_manifest["website_url"],
                "repository_url": owasp_manifest["repository_url"],
                "commit_sha": owasp_manifest["commit_sha"],
                "commit_date": owasp_manifest["commit_date"],
                "license": owasp_manifest["license"],
                "collected_at": owasp_manifest["collected_at"],
                "raw_manifest": "data/raw/cybersecurity/owasp/owasp_manifest.json",
                "documents_collected": owasp_manifest["collected_sheet_count"],
                "documents_processed": owasp_stats["source_docs_processed"],
                "skipped_docs": owasp_stats["skipped_docs"],
            },
            "mitre_cwe": {
                "source_name": cwe_manifest["source_name"],
                "website_url": cwe_manifest["website_url"],
                "downloads_page_url": cwe_manifest["downloads_page_url"],
                "download_url": cwe_manifest["download_url"],
                "cwe_version": cwe_manifest["cwe_version"],
                "cwe_release_date": cwe_manifest["cwe_release_date"],
                "archive_sha256": cwe_manifest["archive_sha256"],
                "xml_sha256": cwe_manifest["xml_sha256"],
                "license": cwe_manifest["license"],
                "collected_at": cwe_manifest["collected_at"],
                "raw_manifest": "data/raw/cybersecurity/cwe/cwe_manifest.json",
                "weaknesses_in_xml": cwe_manifest["weakness_count"],
                "documents_processed": cwe_stats["source_docs_processed"],
                "skipped_deprecated_or_empty": cwe_stats["skipped_deprecated_or_empty"],
            },
        },
    }
    write_json(source_manifest, manifest_path)

    passages_by_source = Counter(rec["source"] for rec in all_records)
    passages_by_category = Counter(rec["category"] for rec in all_records)
    docs_by_source: dict[str, set[str]] = {}
    for rec in all_records:
        docs_by_source.setdefault(rec["source"], set()).add(rec["parent_doc_id"])

    char_lengths = [len(rec["normalized_text"]) for rec in all_records]
    word_lengths = [len(rec["normalized_text"].split()) for rec in all_records]

    corpus_summary: dict[str, Any] = {
        "generated_at": utc_now_iso(),
        "corpus_path": "data/processed/cybersecurity/corpus.jsonl",
        "total_source_documents": sum(len(v) for v in docs_by_source.values()),
        "total_evidence_passages": written_count,
        "documents_per_source": {k: len(v) for k, v in sorted(docs_by_source.items())},
        "passages_per_source": dict(sorted(passages_by_source.items())),
        "passages_per_category": dict(
            sorted(passages_by_category.items(), key=lambda item: (-item[1], item[0]))
        ),
        "average_passage_chars": round(sum(char_lengths) / len(char_lengths), 2)
        if char_lengths
        else 0.0,
        "average_passage_words": round(sum(word_lengths) / len(word_lengths), 2)
        if word_lengths
        else 0.0,
        "owasp_build_stats": owasp_stats,
        "cwe_build_stats": cwe_stats,
        "normalization_policy": {
            "conservative_whitespace_normalization": True,
            "preserves_cwe_cve_ids": True,
            "preserves_protocols_versions_ports_negation": True,
            "lowercase": False,
            "stopword_removal": False,
            "stemming_or_lemmatization": False,
        },
    }
    write_json(corpus_summary, summary_path)
    return corpus_summary


def main() -> None:
    """CLI entry point to build the unified cybersecurity evidence corpus."""
    parser = argparse.ArgumentParser(
        description="Build the CyberVerify AI unified cybersecurity evidence corpus."
    )
    parser.parse_args()
    summary = build_cybersecurity_corpus()
    print(
        f"Built cybersecurity corpus: {summary['total_source_documents']} source documents -> "
        f"{summary['total_evidence_passages']} evidence passages "
        f"(avg {summary['average_passage_words']} words)."
    )


if __name__ == "__main__":
    main()
