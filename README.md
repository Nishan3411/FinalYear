# CyberVerify AI

**Evidence-Based Cybersecurity Claim Verification Using NLP and Transformer-Based Evidence Retrieval**

Given a cybersecurity claim (for example, *"A single SHA-256 hash is enough for password storage"*), the system retrieves evidence passages from authoritative security documentation and, in later phases, labels the claim `SUPPORTS`, `REFUTES` or `NOT_ENOUGH_INFO` with citations.

## Evidence corpus

| Source | Documents | Passages | Licence |
|---|---:|---:|---|
| [OWASP Cheat Sheet Series](https://cheatsheetseries.owasp.org/) (23 sheets, pinned Git commit) | 23 | 986 | CC BY-SA 4.0 |
| [MITRE CWE](https://cwe.mitre.org/) v5.0 | 956 | 4,346 | MITRE CWE Terms of Use |
| **Total** | **979** | **5,332** | |

Passages cover 18 categories (SQL Injection, XSS, CSRF, Authentication, Password Storage, Session Management, TLS, Access Control, API Security, SSRF, Cloud Security, and more).

Each passage in `data/processed/cybersecurity/corpus.jsonl` carries its citation metadata:

| Field | Example |
|---|---|
| `doc_id` | `owasp::SQL_Injection_Prevention_Cheat_Sheet::p0001` |
| `parent_doc_id` | `owasp::SQL_Injection_Prevention_Cheat_Sheet` |
| `source`, `source_version` | `owasp_cheatsheet_series`, `git:28f30c5…` |
| `category`, `title`, `section` | `SQL Injection`, sheet title, heading path |
| `source_url` | canonical OWASP / CWE page |
| `normalized_text` | the passage text that is indexed |
| `cwe_id`, `license`, `collected_at` | |

## Project layout

```
src/
  common/          shared helpers: project paths, JSONL I/O, text normalization
  cybersecurity/   download OWASP + CWE, build and explore the passage corpus
  retrieval/       BM25 retriever, tokenizer, IR metrics, search CLI
tests/             unit tests (no network or real data needed)
data/raw/cybersecurity/        downloaded sources (git-ignored)
data/processed/cybersecurity/  corpus, benchmark schema, candidate claims (git-ignored)
outputs/cybersecurity/         corpus report, benchmark plan (git-ignored)
archive/scifact/   retired SciFact (biomedical) code; its data is kept locally, not in git
```

## Setup

```bash
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Rebuilding the corpus

Run from the project root:

```bash
python -m src.cybersecurity.collect_owasp      # optional: --commit-sha <sha>, --force
python -m src.cybersecurity.collect_cwe        # optional: --force
python -m src.cybersecurity.build_corpus
python -m src.cybersecurity.explore_corpus     # writes outputs/cybersecurity/corpus_exploration_report.json
```

Downloads are HTTPS-only with retries and SHA-256 checksums. ZIP extraction blocks path traversal, symlinks and zip bombs.

## Searching the corpus

```bash
python -m src.retrieval.search_cli --query "A single SHA-256 hash is enough for password storage" --top-k 5
```

From Python:

```python
from src.retrieval import BM25Retriever

retriever = BM25Retriever.from_jsonl()          # defaults to the cyber corpus
for hit in retriever.search("parameterized queries prevent SQL injection", top_k=3):
    print(hit["rank"], hit["doc_id"], hit["source_url"])
```

BM25 scores measure keyword overlap only. A high score does not mean the passage supports or refutes the claim.

## Labelling claims

A local web app for writing and labelling benchmark claims:

```bash
streamlit run app/annotate.py
```

1. Write one atomic claim and pick its category. Optionally set a split group, so related claims (paraphrases, negations, the same CWE rule) stay in the same train/dev/test split.
2. Search the corpus. Leave the query empty to search with the claim text, and also try other wordings (synonyms, CWE numbers, the opposite claim).
3. Tick **Use as evidence** on the passages that support or refute the claim.
4. Choose a label, write the rationale, and save it as a draft or as complete.

The 15 candidate claims can be loaded from the sidebar and labelled under their existing IDs. New claims get the next free `CV-CLAIM-NNNN` ID.

Saved records go to `data/processed/cybersecurity/claims_annotated.jsonl`, which git tracks. They follow `benchmark_schema.json`, plus two audit fields: `search_queries` (every search run for the claim) and `annotated_at`. Evidence text is copied verbatim from the corpus. A record is refused if:

- it is labelled SUPPORTS or REFUTES without evidence passages, or NOT_ENOUGH_INFO with them;
- it is marked complete without a label or a rationale;
- its claim text duplicates another claim.

The tool never sets `reviewer_status` to `approved`; that step belongs to an independent second reviewer.

## Tests

```bash
python -m unittest discover -s tests -t .
```

## Benchmark status

There is no public cybersecurity benchmark with passage-level evidence and three-way labels, so this project builds its own. The schema, label definitions and annotation workflow are in `outputs/cybersecurity/benchmark_plan.md` and `data/processed/cybersecurity/benchmark_schema.json`.

Currently 15 candidate claims exist in `data/processed/cybersecurity/candidate_claims_unverified.jsonl`, all with `label: null`. They must be labelled and reviewed by people before being used for training or evaluation.

When building labelled examples, give every label the same kind of evidence (for example, the top-k retrieved passages). If `NOT_ENOUGH_INFO` examples get longer or different context than the others, a model can learn the length instead of the meaning.

## Archived: SciFact

An earlier phase used the SciFact biomedical dataset. Its scripts, tests and results are in `archive/scifact/` and may be used later as an optional second test set. The archived code is kept for reference; its imports point at the old module paths and need updating before it can run.
