"""Cached analyzer for the ten demo decisions.

    streamlit run app/analyzer.py

Nothing here calls a model. The heads, the extractor and the language-model
notes are already in results/demo/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from src import pipeline
from src.analyzer_view import (
    case_texts,
    confidence,
    guidelines_to_show,
    highlight,
    load_documents,
)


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
    )

    st.sidebar.header("Analyze a decision")
    uploaded = st.sidebar.file_uploader("Decision PDF", type=["pdf"])
    pasted = st.sidebar.text_area("Pasted decision text", height=180)
    analyze_clicked = st.sidebar.button("Analyze", type="primary")

    document = labels[choice]
    live_full_text = None
    if analyze_clicked:
        source = uploaded.getvalue() if uploaded is not None else pasted
        try:
            with st.spinner("Analyzing the decision. Live ModernBERT on a CPU can take a while…"):
                document, live_full_text = pipeline.analyze_with_text(
                    source,
                    retrieve=True,
                    use_cache=True,
                )
        except pipeline.NoFeaturesError as exc:
            st.error(str(exc))
            return

    case = document["case"]
    full_text = live_full_text if live_full_text is not None else texts[case["source_url"]]

    st.title(case["case_number"])
    st.write(
        "A cached reading of one decision: the guidelines the heads put at issue, "
        "the conditions found in the text, similar precedents, and a rationale. "
        "The language model writes the notes and the rationale. It does not make "
        "the prediction or the confidence. Those come from the heads."
    )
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

    model = document["provenance"].get("llm_model") or "the language model"
    st.caption(
        f"The similarity notes and the rationale were written by {model}. "
        "The language model gives no prediction and no confidence. Those come from the heads."
    )

    st.header("Conditions")
    if not document["conditions"]:
        st.info("No condition was found in this decision.")
    for item in document["conditions"]:
        st.subheader(f"{item['code']} · {item['kind']} · {item['source']}")
        st.markdown(highlight(full_text, item["start"], item["end"]), unsafe_allow_html=True)

    st.header("Precedents")
    if not document["precedents"]:
        st.info("No precedent was retrieved.")
    for item in document["precedents"]:
        guidelines = ", ".join(item["guidelines"]) or "none"
        st.markdown(f"[{item['case_number']}]({item['source_url']})")
        st.write(f"Score {item['score']:.3f} · {item['outcome']} · guidelines {guidelines}")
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
        file_name=f"{case['case_number']}.json",
        mime="application/json",
    )


if __name__ == "__main__":
    main()
