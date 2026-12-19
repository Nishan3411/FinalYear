"""Unit tests for annotated-claim storage, record construction, and validation."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from src.annotation.claims_store import (
    build_record,
    load_claims,
    load_schema,
    next_claim_id,
    save_claims,
    summarize_claims,
    upsert_record,
    validate_record,
)


PASSAGES = {
    "cwe::CWE-916::p0001": {
        "doc_id": "cwe::CWE-916::p0001",
        "parent_doc_id": "cwe::CWE-916",
        "source_url": "https://cwe.mitre.org/data/definitions/916.html",
        "normalized_text": "The product generates a hash for a password with insufficient effort.",
    },
    "owasp::Password_Storage_Cheat_Sheet::p0003": {
        "doc_id": "owasp::Password_Storage_Cheat_Sheet::p0003",
        "parent_doc_id": "owasp::Password_Storage_Cheat_Sheet",
        "source_url": "https://cheatsheetseries.owasp.org/cheatsheets/Password_Storage_Cheat_Sheet.html",
        "normalized_text": "Use Argon2id, scrypt, bcrypt or PBKDF2 for password storage.",
    },
    "owasp::Password_Storage_Cheat_Sheet::p0004": {
        "doc_id": "owasp::Password_Storage_Cheat_Sheet::p0004",
        "parent_doc_id": "owasp::Password_Storage_Cheat_Sheet",
        "source_url": "https://cheatsheetseries.owasp.org/cheatsheets/Password_Storage_Cheat_Sheet.html",
        "normalized_text": "Fast hashes such as SHA-256 are unsuitable on their own.",
    },
}


def make(label: str | None = "REFUTES", passage_ids: tuple[str, ...] = tuple(PASSAGES)[:2], **kw):
    args = dict(
        claim_id="CV-CLAIM-0016",
        claim="A single   SHA-256 hash is enough for password storage.",
        category="Password Storage",
        label=label,
        passages=[PASSAGES[p] for p in passage_ids],
        rationale="OWASP recommends slow adaptive hashes; CWE-916 describes the weakness.",
        annotation_status="annotated_complete",
        split_group_id="password-hashing-fast-hash",
        search_queries=["sha-256 password", "sha-256 password", "CWE-916"],
    )
    args.update(kw)
    return build_record(**args)


class TestClaimIds(unittest.TestCase):
    def test_next_claim_id(self) -> None:
        self.assertEqual(next_claim_id([]), "CV-CLAIM-0001")
        self.assertEqual(next_claim_id(["CV-CLAIM-0015", "CV-CLAIM-0002", "other"]), "CV-CLAIM-0016")
        self.assertEqual(next_claim_id(["CV-CLAIM-9999"]), "CV-CLAIM-10000")


class TestBuildRecord(unittest.TestCase):
    def test_derives_evidence_fields_from_passages(self) -> None:
        record = make(passage_ids=tuple(PASSAGES))
        self.assertEqual(record["claim"], "A single SHA-256 hash is enough for password storage.")
        self.assertEqual(record["evidence_passage_ids"], list(PASSAGES))
        self.assertEqual(record["evidence_doc_ids"], ["cwe::CWE-916", "owasp::Password_Storage_Cheat_Sheet"])
        self.assertEqual(len(record["source_urls"]), 2)
        self.assertEqual(record["evidence_text"][0], PASSAGES["cwe::CWE-916::p0001"]["normalized_text"])
        self.assertEqual(record["search_queries"], ["sha-256 password", "CWE-916"])
        self.assertEqual(record["reviewer_status"], "pending_human_review")
        self.assertEqual(record["split_group_id"], "password-hashing-fast-hash")

    def test_blank_split_group_is_omitted(self) -> None:
        self.assertNotIn("split_group_id", make(split_group_id="  "))


class TestValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.schema = load_schema()

    def test_valid_record_passes_schema_and_rules(self) -> None:
        self.assertEqual(validate_record(make(), self.schema, corpus_by_id=PASSAGES), [])

    def test_evidence_label_without_passages_fails(self) -> None:
        problems = validate_record(make("SUPPORTS", ()), self.schema)
        self.assertTrue(any("needs at least one evidence passage" in p for p in problems))

    def test_nei_with_passages_fails_and_without_passes(self) -> None:
        self.assertTrue(validate_record(make("NOT_ENOUGH_INFO"), self.schema))
        self.assertEqual(validate_record(make("NOT_ENOUGH_INFO", ()), self.schema), [])

    def test_complete_requires_label_and_rationale_but_draft_does_not(self) -> None:
        problems = validate_record(make(None, (), rationale=""), self.schema)
        self.assertIn("A completed annotation needs a label.", problems)
        self.assertIn("A completed annotation needs a rationale.", problems)
        draft = make(None, (), rationale="", annotation_status="annotated_draft")
        self.assertEqual(validate_record(draft, self.schema), [])

    def test_tool_cannot_approve(self) -> None:
        problems = validate_record(make(reviewer_status="approved"), self.schema)
        self.assertTrue(any("second reviewer" in p for p in problems))

    def test_short_claim_fails_schema(self) -> None:
        problems = validate_record(make(claim="too short"), self.schema)
        self.assertTrue(any(p.startswith("Schema: claim") for p in problems))

    def test_duplicate_claim_text_detected_but_not_against_itself(self) -> None:
        record = make()
        other = dict(record, claim_id="CV-CLAIM-0003", claim="a single sha-256 hash is ENOUGH for password storage")
        self.assertEqual(validate_record(record, self.schema, [record]), [])
        problems = validate_record(record, self.schema, [other])
        self.assertIn("Same claim text as CV-CLAIM-0003.", problems)

    def test_evidence_text_must_match_corpus(self) -> None:
        record = make()
        record["evidence_text"][0] = "edited text"
        problems = validate_record(record, self.schema, corpus_by_id=PASSAGES)
        self.assertTrue(any("does not match the corpus" in p for p in problems))
        problems = validate_record(make(), self.schema, corpus_by_id={})
        self.assertTrue(any("is not in the corpus" in p for p in problems))


class TestStorage(unittest.TestCase):
    def test_round_trip_upsert_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "claims_annotated.jsonl"
            self.assertEqual(load_claims(path), [])

            first = make(claim_id="CV-CLAIM-0010")
            second = make("NOT_ENOUGH_INFO", (), claim_id="CV-CLAIM-0002", claim="WAFs block all zero-day exploits.")
            records = upsert_record(upsert_record([], first), second)
            save_claims(records, path)
            loaded = load_claims(path)
            self.assertEqual([r["claim_id"] for r in loaded], ["CV-CLAIM-0002", "CV-CLAIM-0010"])

            revised = make("SUPPORTS", claim_id="CV-CLAIM-0010", claim="Fast hashes are unsuitable alone.")
            loaded = upsert_record(loaded, revised)
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[1]["label"], "SUPPORTS")

            summary = summarize_claims(loaded)
            self.assertEqual(summary["total"], 2)
            self.assertEqual(summary["by_label"]["SUPPORTS"], 1)
            self.assertEqual(summary["by_label"]["NOT_ENOUGH_INFO"], 1)
            self.assertEqual(summary["by_label"]["REFUTES"], 0)
            self.assertEqual(summary["avg_passages_per_evidence_claim"], 2.0)


if __name__ == "__main__":
    unittest.main()
