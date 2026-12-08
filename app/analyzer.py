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

import altair as alt
import fitz
import pandas as pd
import streamlit as st

from src import pipeline, schema
from src.analyzer_view import (
    case_texts,
    condition_snippet,
    confidence,
    grouped_conditions,
    guideline_visual_rows,
    guidelines_for_codes,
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
STATUS_COLORS = {
    "Against the person": "#8c3a3a",
    "For the person": "#2c6e8a",
    "Not part of this case": "#9a958c",
}
STATUS_PLAIN = {
    "AGAINST": "Against the person",
    "FOR": "For the person",
    "NOT_AT_ISSUE": "Not part of this case",
}
LETTERS = list("ABCDEFGHIJKLM")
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


def _concern_label(row: pd.Series) -> str:
    return f"{row['guideline']} · {row['name']}"


def _chance_chart(rows: list[dict]) -> alt.Chart:
    frame = pd.DataFrame(guideline_visual_rows(rows))
    frame["concern"] = frame.apply(_concern_label, axis=1)
    frame["call"] = frame["status"].map(STATUS_PLAIN)
    order = frame["concern"].tolist()
    top = max(1.0, float(frame["threshold"].max()))
    bars = (
        alt.Chart(frame)
        .mark_bar(size=18)
        .encode(
            y=alt.Y("concern:N", title=None, sort=order),
            x=alt.X(
                "chance_at_issue:Q",
                title="Chance this concern is part of the case",
                scale=alt.Scale(domain=[0, top]),
                axis=alt.Axis(format="%"),
            ),
            color=alt.Color(
                "call:N",
                title="Model's call",
                scale=alt.Scale(domain=list(STATUS_COLORS), range=list(STATUS_COLORS.values())),
            ),
            tooltip=[
                "concern:N",
                "call:N",
                alt.Tooltip("chance_at_issue:Q", title="Chance it is part of the case", format=".0%"),
                alt.Tooltip("threshold:Q", title="It counts once it passes", format=".0%"),
            ],
        )
    )
    cutoff = (
        alt.Chart(frame)
        .mark_tick(color="#1a1a1a", thickness=2, size=22)
        .encode(y=alt.Y("concern:N", sort=order), x="threshold:Q")
    )
    return (bars + cutoff).properties(
        height=max(180, 42 * len(frame)),
        title="Longer bar means the model is more sure this concern is in play. The tick is the cutoff.",
    )


def _direction_chart(rows: list[dict]) -> alt.Chart:
    frame = pd.DataFrame(guideline_visual_rows(rows))
    frame["concern"] = frame.apply(_concern_label, axis=1)
    long = frame.melt(
        id_vars=["concern"],
        value_vars=["p_for", "p_against"],
        var_name="direction",
        value_name="probability",
    )
    long["direction"] = long["direction"].map({
        "p_for": "For the person",
        "p_against": "Against the person",
    })
    return (
        alt.Chart(long)
        .mark_bar()
        .encode(
            y=alt.Y("concern:N", title=None, sort=frame["concern"].tolist()),
            x=alt.X("probability:Q", title="Chance", axis=alt.Axis(format="%")),
            color=alt.Color(
                "direction:N",
                title=None,
                scale=alt.Scale(
                    domain=["Against the person", "For the person"],
                    range=[STATUS_COLORS["Against the person"], STATUS_COLORS["For the person"]],
                ),
            ),
            yOffset="direction:N",
            tooltip=["concern:N", "direction:N", alt.Tooltip("probability:Q", format=".0%")],
        )
        .properties(
            height=max(180, 56 * len(frame)),
            title="For each concern, the chance it goes against the person or for them",
        )
    )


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
    guideline_filter = st.sidebar.multiselect("Guidelines", options=LETTERS, default=LETTERS)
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
    for warning in document["provenance"].get("warnings", []):
        st.warning(warning)

    recommendation = document["recommendation"]
    driven = ", ".join(recommendation["driven_by"]) or "none"
    heads_model = document["provenance"].get("heads_model") or "—"
    one, two, three, four = st.columns(4)
    one.metric("Recommendation", recommendation["composed"])
    two.metric("Driven by", driven)
    three.metric("Regime", case["regime"] or "—")
    four.metric("Heads", heads_model)
    parts = [
        case["case_number"] or "No case number found",
        case["date"] or "no date",
        case["regime"],
        case["split"] or "no split",
    ]
    st.caption(" · ".join(parts))
    st.caption(recommendation["rule"])

    show_all = st.toggle("Show all 13 guidelines", value=False)
    shown = guidelines_for_codes(guidelines_to_show(document, show_all), guideline_filter)
    st.header("Is this concern part of the case?" if not show_all else "All 13 concerns")
    if not guideline_filter:
        st.info("Pick at least one guideline in the sidebar.")
    elif not shown:
        st.info("None of the selected guidelines are at issue. Turn on all 13 to see the rest.")
    else:
        left, right = st.columns(2)
        with left:
            st.altair_chart(_chance_chart(shown), width="stretch")
        with right:
            st.altair_chart(_direction_chart(shown), width="stretch")
        if any(row.get("model") == pipeline.FALLBACK_MODEL for row in shown):
            st.caption(
                "These chances come from the TF-IDF fallback heads, which are not calibrated."
            )
        cards = st.columns(min(len(shown), 4) or 1)
        for index, row in enumerate(shown):
            status, numbers = guideline_lines(row)
            card = cards[index % len(cards)]
            card.markdown(f"**{row['code']} · {row['name']}**")
            card.write(status)
            card.write(numbers)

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
    groups = [
        (first, items)
        for first, items in grouped_conditions(document)
        if first.get("guideline") in guideline_filter
    ]
    if document["conditions"] and guideline_filter and not groups:
        st.info("No cited condition is on a selected guideline.")
    for first, items in groups:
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
    else:
        scores = pd.DataFrame([
            {"case": item["case_number"], "rank": rank, "score": item["score"], "outcome": item["outcome"]}
            for rank, item in enumerate(document["precedents"], start=1)
        ])
        st.altair_chart(
            alt.Chart(scores)
            .mark_bar(color="#1f4e3d")
            .encode(
                x=alt.X("score:Q", title="Rank-fusion score"),
                y=alt.Y("case:N", title=None, sort=list(scores["case"])),
                tooltip=["rank:Q", "case:N", alt.Tooltip("score:Q", format=".3f"), "outcome:N"],
            )
            .properties(
                height=max(140, 32 * len(scores)),
                title="Closer past cases score higher. The number is a match score, not a percent.",
            ),
            width="stretch",
        )
    for rank, item in enumerate(document["precedents"], start=1):
        guidelines = ", ".join(item["guidelines"]) or "none"
        st.markdown(
            f"[{item['case_number']}]({item['source_url']}) · "
            f"{precedent_label(rank, item['score'])} {item['outcome']} · {guidelines}"
        )
        if item["note"]:
            with st.expander("Similarity note"):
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
