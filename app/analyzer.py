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

from src import pipeline
from src.analyzer_view import (
    case_texts,
    confidence,
    guidelines_to_show,
    highlight,
    load_documents,
    precedent_label,
)
from src.authorities import authorities_for

BROKEN_PDF = "This file could not be read as a PDF."
LOCKED_PDF = "This PDF is password protected, so its text can't be read."


def run_analysis(source: str | bytes) -> tuple[tuple[dict, str] | None, str | None]:
    """((document, full_text), None), or (None, why the decision can't be analyzed)."""
    try:
        if isinstance(source, bytes):
            with fitz.open(stream=source, filetype="pdf") as pdf:
                if pdf.needs_pass:
                    return None, LOCKED_PDF
        return pipeline.analyze_with_text(source), None
    except pipeline.NoFeaturesError as exc:
        return None, str(exc)
    except fitz.FileDataError:
        return None, BROKEN_PDF


@st.cache_data(show_spinner="Loading the ten cached decisions…")
def load():
    documents = load_documents()
    texts = case_texts([doc["case"]["source_url"] for doc in documents])
    return documents, texts


def _percent(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:.0%}"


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
        on_change=lambda: st.session_state.pop("live", None),
    )

    st.sidebar.header("Analyze a decision")
    uploaded = st.sidebar.file_uploader("Decision PDF", type=["pdf"])
    pasted = st.sidebar.text_area("Pasted decision text", height=180)
    analyze_clicked = st.sidebar.button("Analyze", type="primary")

    if analyze_clicked:
        st.session_state.pop("live", None)
        source = uploaded.getvalue() if uploaded is not None else pasted
        with st.spinner("Analyzing the decision. Live ModernBERT on a CPU can take a while…"):
            result, problem = run_analysis(source)
        if problem:
            st.error(problem)
            return
        st.session_state["live"] = result

    if "live" in st.session_state:
        document, full_text = st.session_state["live"]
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
    date = case["date"] or "no date"
    st.write(f"{case['case_number']} · {date} · {case['regime']} · {case['split'] or 'no split'}")

    show_all = st.toggle("Show all 13 guidelines", value=False)
    shown = guidelines_to_show(document, show_all)
    st.header("Guidelines at issue" if not show_all else "All guidelines")
    if not shown:
        st.info("No guideline is at issue in this cached reading.")
    for row in shown:
        caveat = " Less reliable." if row["tier"] == "caveat" else ""
        st.subheader(f"{row['code']} · {row['name']}")
        st.write(f"{row['status']} · {row['tier']}.{caveat}")
        st.write(
            f"Confidence {_percent(confidence(row))}. "
            f"p(for) {_percent(row['p_for'])}. p(against) {_percent(row['p_against'])}."
        )

    recommendation = document["recommendation"]
    direct = recommendation["direct"]
    direct_text = direct["outcome"] if direct else "not available"
    driven = ", ".join(recommendation["driven_by"]) or "none"
    st.header("Recommendation")
    st.write(f"{recommendation['composed']}. Driven by {driven}.")
    st.caption(recommendation["rule"])
    st.write(f"Direct outcome: {direct_text}.")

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
    for item in document["conditions"]:
        st.subheader(f"{item['code']} · {item['kind']} · {item['source']}")
        st.markdown(highlight(full_text, item["start"], item["end"]), unsafe_allow_html=True)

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
