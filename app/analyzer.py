"""Analyzer for the ten demo decisions, or one uploaded or pasted decision.

    streamlit run app/analyzer.py

The demo cases are read from results/demo/. A new decision runs through
src.pipeline, which runs the heads, the extractor and precedent search. Neither
path makes a language-model call. Precedent search for a new decision needs
BAAI/bge-small-en-v1.5 in the Hugging Face cache, so run the app online once.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import fitz
import streamlit as st

from src import pipeline, schema
from src.analyzer_view import (
    case_texts,
    condition_snippet,
    confidence,
    grouped_conditions,
    guidelines_to_show,
    load_documents,
    precedent_label,
)
from src.authorities import authorities_for

BROKEN_PDF = "This file could not be read as a PDF."
LOCKED_PDF = "This PDF is password protected, so its text can't be read."
NO_TEXT_PDF = (
    "This PDF has no text layer, so it is probably a scan. The analyzer reads text only. "
    "Paste the decision's text instead, or use a PDF with selectable text."
)
NO_INPUT = "Upload a decision PDF or paste the decision's text first."
TWO_INPUTS = "Both a PDF and pasted text are in the sidebar. Remove one so it is clear which decision to analyze."
NO_HEADS = (
    "The TF-IDF fallback heads are not on disk and there is no ModernBERT checkpoint. "
    "Run `python -m src.pipeline --fit-fallback` once, then analyze again."
)
NO_MODEL = (
    "The analysis could not load a file or model it needs. If this machine is offline, run the app "
    "online once so the BAAI/bge-small-en-v1.5 embedding model is cached."
)
STATUS_LABELS = {"NOT_AT_ISSUE": "Not at issue", "FOR": "FOR", "AGAINST": "AGAINST"}
SOURCE_LABELS = {"rule": "Rule-based extractor", "llm": "Language-model quote, checked against the text"}
LIVE = "live"


@st.cache_data(show_spinner=False, max_entries=16)
def _analyze(source: str | bytes) -> tuple[dict, str]:
    """Only a finished analysis is cached. A failure raises, and Streamlit does not cache it."""
    return pipeline.analyze_with_text(source)


def run_analysis(source: str | bytes) -> tuple[tuple[dict, str] | None, str | None]:
    """((document, full_text), None), or (None, why the decision can't be analyzed)."""
    try:
        if isinstance(source, bytes):
            with fitz.open(stream=source, filetype="pdf") as pdf:
                if pdf.needs_pass:
                    return None, LOCKED_PDF
                if not "".join(page.get_text() for page in pdf).strip():
                    return None, NO_TEXT_PDF
        return _analyze(source), None
    except pipeline.NoFeaturesError as exc:
        return None, str(exc)
    except fitz.FileDataError:
        return None, BROKEN_PDF
    except schema.DocumentError as exc:
        return None, f"The analysis built a document that failed the schema check, so it is not shown. {exc}"
    except FileNotFoundError as exc:
        if not pipeline.FALLBACK_PATH.exists():
            return None, NO_HEADS
        return None, f"A file the analysis needs is missing: {exc}"
    except OSError as exc:
        return None, f"{NO_MODEL} Details: {exc}"
    except Exception as exc:  # noqa: BLE001 - the page shows a message, never a traceback
        return None, f"The analysis failed with {type(exc).__name__}: {exc}"


def chosen_source(uploaded, pasted: str) -> tuple[str | bytes | None, str | None]:
    """(what to analyze, None), or (None, why nothing can be analyzed yet)."""
    has_text = bool(pasted and pasted.strip())
    if uploaded is not None and has_text:
        return None, TWO_INPUTS
    if uploaded is not None:
        return uploaded.getvalue(), None
    if has_text:
        return pasted, None
    return None, NO_INPUT


@st.cache_data(show_spinner="Loading the ten cached decisions…")
def load():
    documents = load_documents()
    texts = case_texts([doc["case"]["source_url"] for doc in documents])
    return documents, texts


def _percent(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:.0%}"


def _drop_live() -> None:
    st.session_state.pop(LIVE, None)


def guideline_lines(row: dict) -> tuple[str, str]:
    """The status line and the probability line for one guideline."""
    caveat = " Less reliable." if row["tier"] == "caveat" else ""
    status = f"{STATUS_LABELS[row['status']]} · {row['tier']}.{caveat}"
    shares = f"p(for) {_percent(row['p_for'])}. p(against) {_percent(row['p_against'])}."
    if row["status"] == "NOT_AT_ISSUE":
        return status, f"p(not at issue) {_percent(row['p_not_at_issue'])}. {shares}"
    if row["model"] == pipeline.FALLBACK_MODEL:
        lead = f"Probability {_percent(confidence(row))}, from the TF-IDF fallback heads, which are not calibrated."
    else:
        lead = f"Confidence {_percent(confidence(row))}."
    return status, f"{lead} {shares}"


def main() -> None:
    st.set_page_config(page_title="DOHA analyzer", layout="wide")
    st.markdown(
        """
        <style>
            .block-container {padding-top: 1.4rem; max-width: 980px;}
            h1 {font-weight: 600; letter-spacing: -0.02em;}
            mark {background: #f3e3a1; padding: 0 0.15rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )

    documents, texts = load()
    labels = {
        doc["case"]["case_number"]: doc
        for doc in documents
    }
    choice = st.sidebar.selectbox(
        "Case",
        options=list(labels),
        format_func=lambda number: f"{number} · {labels[number]['case']['date'] or 'no date'}",
        on_change=_drop_live,
    )
    notice = st.sidebar.container()

    st.sidebar.header("Analyze a decision")
    uploaded = st.sidebar.file_uploader("Decision PDF", type=["pdf"])
    pasted = st.sidebar.text_area("Pasted decision text", height=180)
    analyze_clicked = st.sidebar.button("Analyze", type="primary")

    if analyze_clicked:
        _drop_live()
        source, problem = chosen_source(uploaded, pasted)
        if source is not None:
            what = "the PDF" if isinstance(source, bytes) else "the pasted text"
            with st.spinner(f"Analyzing {what}. Live ModernBERT on a CPU can take a while…"):
                result, problem = run_analysis(source)
            if result is not None:
                st.session_state[LIVE] = result
        if problem:
            st.error(problem)
            st.caption("The cached case chosen in the sidebar is shown below.")

    if LIVE in st.session_state:
        notice.info("The page shows the decision you analyzed, not the case above.")
        notice.button("Back to the cached case", on_click=_drop_live)
        document, full_text = st.session_state[LIVE]
    else:
        document = labels[choice]
        full_text = texts[document["case"]["source_url"]]
    case = document["case"]
    model = document["provenance"].get("llm_model")

    st.title(case["case_number"] or "New decision")
    st.write(
        "The guidelines the heads put at issue, the conditions found in the text and similar precedents. "
        "The prediction and the confidence come from the heads."
    )
    for warning in document["provenance"].get("warnings", []):
        st.warning(warning)
    heads_model = document["provenance"].get("heads_model")
    if heads_model:
        st.caption(f"Heads model: {heads_model}")

    st.header("Case")
    parts = [
        case["case_number"] or "No case number found",
        case["date"] or "no date",
        case["regime"],
        case["split"] or "no split",
    ]
    st.write(" · ".join(parts))

    show_all = st.toggle("Show all 13 guidelines", value=False)
    shown = guidelines_to_show(document, show_all)
    st.header("Guidelines at issue" if not show_all else "All guidelines")
    if not shown:
        st.info("The heads put no guideline at issue in this decision.")
    for row in shown:
        status, numbers = guideline_lines(row)
        st.subheader(f"{row['code']} · {row['name']}")
        st.write(status)
        st.write(numbers)

    recommendation = document["recommendation"]
    driven = ", ".join(recommendation["driven_by"]) or "none"
    st.header("Recommendation")
    st.write(f"{recommendation['composed']}. Driven by {driven}.")
    st.caption(recommendation["rule"])

    if model:
        st.caption(
            f"The similarity notes and the rationale were written by {model}. "
            "The language model gives no prediction and no confidence. Those come from the heads."
        )
    else:
        st.info("This is new text, so it has no language-model quotes, similarity notes or rationale.")

    st.header("Conditions")
    if not document["conditions"]:
        st.info("No condition was found in this decision.")
    for first, items in grouped_conditions(document):
        found = "1 passage" if len(items) == 1 else f"{len(items)} passages"
        st.subheader(f"{first['code']} · {first['kind']} · {found}")
        st.caption(first["text"])
        for item in items:
            st.markdown(
                f"<small>{SOURCE_LABELS.get(item['source'], item['source'])}</small><br>"
                f"{condition_snippet(full_text, item)}",
                unsafe_allow_html=True,
            )

    authorities = authorities_for(document, full_text)
    if authorities:
        st.subheader("Authorities")
        for item in authorities:
            sections = "; ".join(
                f"{section['citation']} ({section['topic']})" for section in item["sections"]
            )
            st.write(f"{item['name']}, {item['citation']}. {sections}.")

    st.header("Precedents")
    if not document["precedents"]:
        st.info("No precedent was retrieved.")
    for rank, item in enumerate(document["precedents"], start=1):
        guidelines = ", ".join(item["guidelines"]) or "none"
        st.markdown(f"[{item['case_number']}]({item['source_url']})")
        st.write(
            f"{precedent_label(rank, item['score'])} "
            f"{item['outcome']} · guidelines {guidelines}"
        )
        if item["note"]:
            st.write(item["note"])

    st.header("Rationale")
    rationale = document["rationale"]
    if rationale is None or not rationale["text"].strip():
        st.info("No rationale was written for this decision.")
    else:
        st.write(rationale["text"])

    st.download_button(
        "Download JSON",
        data=json.dumps(document, indent=2),
        file_name=f"{case['case_number'] or 'decision'}.json",
        mime="application/json",
    )


if __name__ == "__main__":
    main()
