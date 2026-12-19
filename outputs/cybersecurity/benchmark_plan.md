# CyberVerify AI: Cybersecurity Claim Verification Benchmark & Annotation Plan

## 1. Investigation of Existing Public Benchmarks

Before designing a custom benchmark, we evaluated existing cybersecurity and claim-verification datasets against the requirements of **evidence-based cybersecurity claim verification** (requiring atomic claims paired with authoritative evidence passage annotations and three-way verification labels: `SUPPORTS`, `REFUTES`, and `NOT_ENOUGH_INFO`).

### 1.1 Findings on Existing Cybersecurity Benchmarks

| Benchmark | Primary Task | Evidence Passages? | 3-Way Verification (`SUPPORTS` / `REFUTES` / `NOT_ENOUGH_INFO`)? | Suitability for CyberVerify AI |
| :--- | :--- | :--- | :--- | :--- |
| **CyberMetric** (`arXiv:2402.07688`) | Multiple-choice cybersecurity Q&A (`CyberMetric-80/500/2000/10000`) | No gold passage-level rationale spans in standard QA evaluation | No (4-option MCQ accuracy) | **Not a claim verification benchmark** (evaluates closed/open-book QA knowledge, not NLI against retrieved passages). |
| **CTIBench** (NeurIPS 2024) | Threat intelligence tasks: CVE→CWE mapping (`CTI-RCM`), ATT&CK extraction (`CTI-ATE`), CVSS scoring (`CTI-VSP`), CTI MCQ, threat actor attribution | No FEVER/SciFact-style claim-to-passage rationale annotations | No | **Not a claim verification benchmark** (evaluates CTI taxonomy mapping and severity prediction). |
| **CyberSecEval** | Code insecurity, cyberattack helpfulness, prompt injection | No | No | **Safety/risk benchmark**, not evidence-grounded claim verification. |
| **SciFact / FEVER / AVeriTeC** | Evidence-based claim verification | Yes (sentence/passage rationales) | Yes (`SUPPORT`/`CONTRADICT`/`NEI` or `SUPPORTS`/`REFUTES`/`NOT_ENOUGH_INFO`) | **Methodological reference**; domains are biomedical science and general Wikipedia/fact-checking, not cybersecurity. |

### 1.2 Conclusion

No publicly available, appropriately licensed cybersecurity dataset provides passage-level evidence annotations over authoritative defensive security documentation (such as OWASP Cheat Sheets and MITRE CWE) with `SUPPORTS`, `REFUTES`, and `NOT_ENOUGH_INFO` labels. Consequently, CyberVerify AI requires a **custom human-annotated cybersecurity claim verification benchmark**, while retaining **SciFact** strictly as a separate, preserved research benchmark for methodology validation.

---

## 2. Custom Annotation Schema

All benchmark records will adhere to `data/processed/cybersecurity/benchmark_schema.json` and the template in `data/processed/cybersecurity/annotation_template.json`:

1. `claim_id` (`string`): Deterministic unique ID (`CV-CLAIM-0001`, ...).
2. `claim` (`string`): Single atomic, self-contained cybersecurity claim.
3. `category` (`string`): Cybersecurity domain category aligned with the evidence corpus.
4. `label` (`"SUPPORTS" | "REFUTES" | "NOT_ENOUGH_INFO" | null`): Verification stance; strictly `null` prior to human verification.
5. `evidence_doc_ids` (`list[str]`): Parent document identifiers (`parent_doc_id` from `corpus.jsonl`, e.g., `owasp::SQL_Injection_Prevention_Cheat_Sheet`, `cwe::CWE-89`).
6. `evidence_passage_ids` (`list[str]`): Passage-level `doc_id` identifiers from `corpus.jsonl` (e.g., `owasp::SQL_Injection_Prevention_Cheat_Sheet::p0004`).
7. `evidence_text` (`list[str]`): Verbatim `normalized_text` excerpts from the cited passages.
8. `source_urls` (`list[str]`): Canonical OWASP or MITRE CWE URLs for attribution and auditability.
9. `annotation_rationale` (`string`): Concise human explanation linking the cited evidence passages to the verdict (or documenting corpus coverage gaps for `NOT_ENOUGH_INFO`).
10. `annotation_status` (`"unverified_candidate" | "annotated_draft" | "annotated_complete"`).
11. `reviewer_status` (`"pending_human_review" | "needs_revision" | "approved"`).

---

## 3. Label Definitions (Including Corpus-Relative `NOT_ENOUGH_INFO`)

- **`SUPPORTS`**: One or more passages in `data/processed/cybersecurity/corpus.jsonl` explicitly establish that the claim holds under the stated conditions.
- **`REFUTES`**: One or more passages in `data/processed/cybersecurity/corpus.jsonl` directly contradict the claim (e.g., recommending against a practice claimed to be safe, or identifying a missing condition that invalidates an absolute claim).
- **`NOT_ENOUGH_INFO` (Corpus-Relative Definition)**: Strictly defined **relative to the collected CyberVerify AI corpus** (OWASP Cheat Sheet Series + MITRE CWE v5.0). A claim receives `NOT_ENOUGH_INFO` when the collected corpus neither confirms nor refutes it—for example, claims about specific regional regulations, vendor-specific proprietary timelines, or product-specific CVEs absent from the collected corpus. This does **not** mean the claim is universally unverifiable in external standards or regulatory documents.

---

## 4. Illustrative Unverified Candidate Claims

Fifteen illustrative candidate claims have been prepared in `data/processed/cybersecurity/candidate_claims_unverified.jsonl`, covering 15 topics (`SQL Injection`, `Cross-Site Scripting`, `Cross-Site Request Forgery`, `Authentication`, `Password Storage`, `Session Management`, `Cryptographic Storage`, `Transport Layer Security`, `Access Control`, `File Upload Security`, `API Security`, `Server-Side Request Forgery`, `Input Validation`, `Logging`, and `Cloud Security`).

- **Strict Ground-Truth Integrity**: Every candidate claim currently has `label: null`, `annotation_status: "unverified_candidate"`, and `reviewer_status: "pending_human_review"`.
- **No AI-Generated Ground Truth**: No model-generated labels are included or presented as ground truth.
- **No Training Usage**: These unverified candidate claims must **not** be used for model training or automated evaluation until human annotators and independent reviewers complete and approve their labels against `corpus.jsonl`.

---

## 5. Human Annotation & Adjudication Workflow

1. **Primary Annotation**: A domain-qualified annotator retrieves candidate passages from `corpus.jsonl`, inspects the original OWASP/CWE context, assigns `label`, records exact `evidence_doc_ids`, `evidence_passage_ids`, `evidence_text`, `source_urls`, and writes `annotation_rationale`, setting `annotation_status = "annotated_complete"`.
2. **Independent Secondary Review**: A second reviewer audits the claim, rationale, and cited passages without relying on unverified heuristics, either approving (`reviewer_status = "approved"`) or returning (`"needs_revision"`).
3. **Inter-Annotator Agreement**: Measure Cohen's kappa ($\kappa$) on double-annotated subsets before locking benchmark splits.

---

## 6. Future Train / Development / Test Split Strategy (Anti-Leakage Design)

To avoid inflated evaluation metrics caused by paraphrase leakage or near-duplicate security advice across splits:

1. **Cluster-Based Grouped Splitting (`split_group_id`)**:
   - Group all claims by **claim cluster / paraphrase family / specific rule-or-CWE subtopic** (e.g., all claims testing `HttpOnly` / `CWE-1004` or `Argon2id` password hashing share a `split_group_id`) before partitioning into train, dev, and test sets.
   - Never split paraphrases, negated counterparts, or minimally edited variants of the same claim across different splits.
2. **Source-Document / Topic Stratification with Disjoint Sub-Topics**:
   - Stratify across the high-level cybersecurity categories so `dev` and `test` represent all major domains while keeping individual `split_group_id` clusters strictly disjoint across `train`, `dev`, and `test`.
3. **Automated Cross-Split Leakage Verification**:
   - Reuse and extend `check_cross_split_leakage` from `src/preprocessing/prepare_claims.py` to enforce zero shared `claim_id`s, zero normalized text duplicates, zero `split_group_id` overlaps, and n-gram / embedding near-duplicate checks across splits.
4. **End-to-End Retrieval Integrity**:
   - During evaluation, retrieval components must search the full `corpus.jsonl` without access to `evidence_doc_ids`, `evidence_passage_ids`, or `source_urls`.
