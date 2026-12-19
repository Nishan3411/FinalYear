"""CyberVerify AI claim labelling helper (Streamlit).

Run from the project root:
    streamlit run app/annotate.py

Write a cybersecurity claim, search the OWASP / MITRE CWE corpus with BM25, tick the
passages that serve as evidence, choose a label, explain why, and save. Records are
written to data/processed/cybersecurity/claims_annotated.jsonl in the benchmark schema.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from src.annotation.claims_store import (  # noqa: E402
    build_record,
    default_annotated_path,
    default_candidates_path,
    load_claims,
    load_schema,
    next_claim_id,
    save_claims,
    summarize_claims,
    upsert_record,
    validate_record,
)
from src.cybersecurity.config import VERDICT_LABELS  # noqa: E402
from src.retrieval.bm25_retriever import BM25Retriever  # noqa: E402


NO_LABEL = "(not decided yet)"
LABEL_HELP = {
    "SUPPORTS": "A corpus passage explicitly confirms the claim, without unstated assumptions.",
    "REFUTES": "A corpus passage directly contradicts the claim.",
    "NOT_ENOUGH_INFO": "After several searches, the corpus neither confirms nor refutes the claim. "
    "Cite no passages; explain what you searched for.",
}
STATUS_LABELS = {"annotated_draft": "Draft (come back later)", "annotated_complete": "Complete"}
ANNOTATED_PATH = default_annotated_path()
CANDIDATES_PATH = default_candidates_path()


@st.cache_resource(show_spinner="Building BM25 index over the cyber corpus…")
def get_retriever() -> BM25Retriever:
    return BM25Retriever.from_jsonl()


@st.cache_resource
def get_corpus_by_id() -> dict[str, dict[str, Any]]:
    return {doc["doc_id"]: doc for doc in get_retriever().documents}


@st.cache_resource
def get_categories() -> list[str]:
    return sorted({doc.get("category") or "" for doc in get_retriever().documents} - {""})


@st.cache_resource
def get_schema() -> dict[str, Any]:
    return load_schema()


# --------------------------------------------------------------------------- state


def all_known_ids(annotated: list[dict[str, Any]], candidates: list[dict[str, Any]]) -> list[str]:
    return [r["claim_id"] for r in annotated] + [r["claim_id"] for r in candidates]


def clear_evidence_checkboxes() -> None:
    for key in [k for k in st.session_state if str(k).startswith("use::")]:
        del st.session_state[key]


def fill_form(record: dict[str, Any] | None, claim_id: str) -> None:
    """Load a record (or a blank form) into the widgets' session state."""
    record = record or {}
    clear_evidence_checkboxes()
    st.session_state.claim_id = claim_id
    st.session_state.claim_text = record.get("claim", "")
    st.session_state.category = record.get("category") or get_categories()[0]
    st.session_state.split_group_id = record.get("split_group_id", "")
    st.session_state.label = record.get("label") or NO_LABEL
    st.session_state.rationale = record.get("annotation_rationale", "")
    st.session_state.status = (
        record["annotation_status"]
        if record.get("annotation_status") in STATUS_LABELS
        else "annotated_draft"
    )
    st.session_state.selected = list(record.get("evidence_passage_ids") or [])
    st.session_state.queries = list(record.get("search_queries") or [])
    st.session_state.search_query = ""
    st.session_state.results = []
    st.session_state.save_problems = []
    st.session_state.saved_message = ""


def init_state() -> None:
    if "claim_id" in st.session_state:
        return
    annotated = load_claims(ANNOTATED_PATH)
    candidates = load_claims(CANDIDATES_PATH)
    fill_form(None, next_claim_id(all_known_ids(annotated, candidates)))


# ----------------------------------------------------------------------- callbacks


def on_new_claim() -> None:
    annotated = load_claims(ANNOTATED_PATH)
    candidates = load_claims(CANDIDATES_PATH)
    fill_form(None, next_claim_id(all_known_ids(annotated, candidates)))


def on_load_claim() -> None:
    choice = st.session_state.get("load_choice")
    if not choice:
        return
    claim_id = choice.split(" ", 1)[0]
    records = {r["claim_id"]: r for r in load_claims(CANDIDATES_PATH)}
    records.update({r["claim_id"]: r for r in load_claims(ANNOTATED_PATH)})
    record = records.get(claim_id)
    if record is not None:
        fill_form(record, claim_id)


def on_search() -> None:
    query = st.session_state.search_query.strip() or st.session_state.claim_text.strip()
    if not query:
        st.session_state.results = []
        return
    hits = get_retriever().search(query, top_k=int(st.session_state.top_k))
    st.session_state.results = [hit["doc_id"] for hit in hits]
    st.session_state.result_scores = {hit["doc_id"]: hit["score"] for hit in hits}
    st.session_state.last_query = query
    if query not in st.session_state.queries:
        st.session_state.queries.append(query)


def on_toggle(passage_id: str) -> None:
    selected: list[str] = st.session_state.selected
    if st.session_state[f"use::{passage_id}"]:
        if passage_id not in selected:
            selected.append(passage_id)
    elif passage_id in selected:
        selected.remove(passage_id)


def on_remove(passage_id: str) -> None:
    if passage_id in st.session_state.selected:
        st.session_state.selected.remove(passage_id)
    st.session_state[f"use::{passage_id}"] = False


def on_save() -> None:
    corpus = get_corpus_by_id()
    label = None if st.session_state.label == NO_LABEL else st.session_state.label
    record = build_record(
        claim_id=st.session_state.claim_id,
        claim=st.session_state.claim_text,
        category=st.session_state.category,
        label=label,
        passages=[corpus[pid] for pid in st.session_state.selected if pid in corpus],
        rationale=st.session_state.rationale,
        annotation_status=st.session_state.status,
        split_group_id=st.session_state.split_group_id,
        search_queries=st.session_state.queries,
    )
    annotated = load_claims(ANNOTATED_PATH)
    candidates = load_claims(CANDIDATES_PATH)
    problems = validate_record(
        record, get_schema(), other_records=annotated + candidates, corpus_by_id=corpus
    )
    st.session_state.save_problems = problems
    st.session_state.saved_message = ""
    if problems:
        return
    save_claims(upsert_record(annotated, record), ANNOTATED_PATH)
    st.session_state.saved_message = (
        f"Saved {record['claim_id']} as {STATUS_LABELS[record['annotation_status']].split(' ')[0].lower()}"
        f" ({record['label'] or 'no label yet'})."
    )


# -------------------------------------------------------------------------- layout


def render_sidebar(annotated: list[dict[str, Any]], candidates: list[dict[str, Any]]) -> None:
    with st.sidebar:
        st.header("Progress")
        summary = summarize_claims(annotated)
        complete = summary["by_status"].get("annotated_complete", 0)
        st.metric("Claims saved", summary["total"], help=f"{complete} complete")
        cols = st.columns(3)
        short_names = {"SUPPORTS": "Supports", "REFUTES": "Refutes", "NOT_ENOUGH_INFO": "NEI"}
        for col, label in zip(cols, VERDICT_LABELS):
            col.metric(short_names[label], summary["by_label"][label])
        if summary["total"]:
            st.caption(
                f"Avg. evidence passages per SUPPORTS/REFUTES claim: "
                f"{summary['avg_passages_per_evidence_claim']:.1f}"
            )
            with st.expander("By category"):
                for category, count in summary["by_category"].items():
                    st.write(f"{category}: {count}")

        st.divider()
        st.button("Start a new claim", on_click=on_new_claim, width="stretch", type="primary")

        annotated_ids = {r["claim_id"] for r in annotated}
        options = [
            f"{r['claim_id']} [{r.get('label') or r.get('annotation_status')}] {r['claim'][:60]}"
            for r in annotated
        ] + [
            f"{r['claim_id']} [candidate] {r['claim'][:60]}"
            for r in candidates
            if r["claim_id"] not in annotated_ids
        ]
        st.selectbox(
            "Edit a saved claim or label a candidate",
            options,
            index=None,
            placeholder="Choose a claim…",
            key="load_choice",
        )
        st.button("Load", on_click=on_load_claim, width="stretch")

        st.divider()
        shown = (
            ANNOTATED_PATH.relative_to(PROJECT_ROOT)
            if ANNOTATED_PATH.is_relative_to(PROJECT_ROOT)
            else ANNOTATED_PATH
        )
        st.caption(f"Saving to `{shown}`")


def render_result(passage: dict[str, Any], score: float | None) -> None:
    pid = passage["doc_id"]
    key = f"use::{pid}"
    st.session_state.setdefault(key, pid in st.session_state.selected)
    with st.container(border=True):
        top = st.columns([0.75, 0.25])
        top[0].markdown(f"**{passage.get('title')}** › {passage.get('section')}")
        top[1].checkbox("Use as evidence", key=key, on_change=on_toggle, args=(pid,))
        meta = f"`{pid}` · {passage.get('category')}"
        if score is not None:
            meta += f" · BM25 {score:.1f}"
        st.caption(meta)
        st.write(passage.get("normalized_text"))
        if passage.get("source_url"):
            st.markdown(f"[Open source page]({passage['source_url']})")


def main() -> None:
    st.set_page_config(page_title="CyberVerify claim labelling", layout="wide")
    init_state()
    corpus = get_corpus_by_id()
    annotated = load_claims(ANNOTATED_PATH)
    candidates = load_claims(CANDIDATES_PATH)
    render_sidebar(annotated, candidates)

    st.title(f"Claim {st.session_state.claim_id}")

    # 1. Claim
    st.text_area(
        "Claim",
        key="claim_text",
        height=80,
        placeholder="One atomic, checkable statement, e.g. "
        "“A single SHA-256 hash is enough for password storage.”",
    )
    cols = st.columns(2)
    categories = get_categories()
    if st.session_state.category not in categories:
        categories = [st.session_state.category, *categories]
    cols[0].selectbox("Category", categories, key="category")
    cols[1].text_input(
        "Split group (optional)",
        key="split_group_id",
        help="Give related claims (paraphrases, negations, same CWE rule) the same group "
        "so they land in the same train/dev/test split, e.g. password-hashing-sha256.",
    )

    left, right = st.columns([0.6, 0.4], gap="large")

    # 2. Search and pick evidence
    with left:
        st.subheader("Find evidence")
        search_cols = st.columns([0.7, 0.3])
        search_cols[0].text_input(
            "Search query",
            key="search_query",
            placeholder="Leave empty to search with the claim text",
        )
        search_cols[1].number_input("Results", min_value=1, max_value=50, value=10, key="top_k")
        st.button("Search corpus", on_click=on_search, type="primary")
        st.caption(
            "Try several wordings (synonyms, CWE numbers, the opposite claim). "
            "Every query you run is saved with the claim."
        )
        if st.session_state.results:
            st.caption(f"Results for: “{st.session_state.get('last_query', '')}”")
            scores = st.session_state.get("result_scores", {})
            for pid in st.session_state.results:
                render_result(corpus[pid], scores.get(pid))
        elif st.session_state.get("last_query"):
            st.info("No passages share any words with that query.")

    # 3. Decide
    with right:
        st.subheader(f"Selected evidence ({len(st.session_state.selected)})")
        if not st.session_state.selected:
            st.caption("Tick “Use as evidence” on a search result to add it here.")
        for pid in list(st.session_state.selected):
            passage = corpus.get(pid)
            row = st.columns([0.8, 0.2])
            row[0].markdown(
                f"`{pid}`  \n{(passage or {}).get('normalized_text', '(missing from corpus)')[:220]}…"
            )
            row[1].button("Remove", key=f"remove::{pid}", on_click=on_remove, args=(pid,))

        st.divider()
        st.radio("Label", [NO_LABEL, *VERDICT_LABELS], key="label", horizontal=True)
        if st.session_state.label in LABEL_HELP:
            st.caption(LABEL_HELP[st.session_state.label])
        st.text_area(
            "Rationale",
            key="rationale",
            height=120,
            placeholder="Why do the selected passages support or refute the claim? "
            "For NOT_ENOUGH_INFO: what did you search for, and what was missing?",
        )
        st.radio(
            "Status",
            list(STATUS_LABELS),
            format_func=STATUS_LABELS.get,
            key="status",
            horizontal=True,
        )
        if st.session_state.queries:
            with st.expander(f"Searches recorded ({len(st.session_state.queries)})"):
                for query in st.session_state.queries:
                    st.write(f"• {query}")

        st.button("Save claim", on_click=on_save, type="primary", width="stretch")
        for problem in st.session_state.save_problems:
            st.error(problem)
        if st.session_state.saved_message:
            st.success(st.session_state.saved_message)


main()
