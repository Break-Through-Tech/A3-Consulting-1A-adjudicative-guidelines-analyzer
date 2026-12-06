"""DOHA decision dashboard.

    streamlit run app/dashboard.py

The page is one pass: what happened, then direction, then whether the labels
can be trusted, then what cleaning changed. Filters stay in the sidebar so
the choice is small and in a place people already expect.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import altair as alt
import pandas as pd
import streamlit as st

from src.config import GUIDELINE_NAMES
from src.dashboard_data import (
    COLUMNS,
    OUTCOMES,
    REGIMES,
    REGIME_LABELS,
    TIER_LABELS,
    TIERS,
    apply_view,
    cases_with_guidelines,
    direction_rates,
    guideline_comparison,
    outcome_comparison,
    outcome_frame,
    prepare,
    tier_coverage,
    year_disagreement,
)
from src.dataset import load_cases

OUTCOME_COLORS = {
    "Denied": "#8c3a3a",
    "Granted": "#2c6e8a",
    "Sent back": "#c48a2a",
    "Revoked": "#5c4a6a",
    "No final ruling": "#9a958c",
}
OUTCOME_PLAIN = {
    "DENIED": "Denied",
    "GRANTED": "Granted",
    "REMANDED": "Sent back",
    "REVOKED": "Revoked",
    "Unresolved": "No final ruling",
}
DIRECTION_COLORS = {"Against the person": "#8c3a3a", "For the person": "#2c6e8a"}


@st.cache_data(show_spinner="Loading decisions…")
def load() -> pd.DataFrame:
    return prepare(load_cases(pool=False, columns=COLUMNS))


def _plain_outcome(value: str) -> str:
    return OUTCOME_PLAIN.get(value, "No final ruling")


def _outcome_scale() -> alt.Scale:
    domain = list(OUTCOME_COLORS)
    return alt.Scale(domain=domain, range=[OUTCOME_COLORS[name] for name in domain])


def _concern(code: str) -> str:
    name = GUIDELINE_NAMES.get(code, "")
    return f"{code} · {name}" if name else str(code)


def main() -> None:
    st.set_page_config(page_title="DOHA decisions", layout="wide")
    st.markdown(
        """
        <style>
            .block-container {padding-top: 1.4rem; max-width: 1080px;}
            h1 {font-weight: 600; letter-spacing: -0.02em;}
            h2 {font-weight: 600; padding-top: 0.6rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )

    df = load()
    years = df["decision_year"].dropna()
    year_min = int(years.min()) if len(years) else 1996
    year_max = int(years.max()) if len(years) else 2026

    st.sidebar.header("Filters")
    tier_choice = st.sidebar.radio(
        "Label tier",
        options=["formal_ruling", "inherited_from_hearing", "regex_fallback", "none", "all"],
        format_func=lambda key: "All tiers" if key == "all" else TIER_LABELS[key],
        index=0,
    )
    regime_choice = st.sidebar.multiselect(
        "Citation regime",
        options=REGIMES,
        default=REGIMES,
        format_func=lambda key: REGIME_LABELS[key],
    )
    guideline_choice = st.sidebar.multiselect(
        "Guidelines",
        options=list("ABCDEFGHIJKLM"),
        default=list("ABCDEFGHIJKLM"),
    )
    chosen_years = st.sidebar.slider(
        "Decision year",
        min_value=year_min,
        max_value=year_max,
        value=(year_min, year_max),
    )
    st.sidebar.caption(
        "The year is the date of the decision, not the year in the docket number. "
        "A file opened in 2003 can be decided in 2007."
    )

    if tier_choice == "all":
        st.sidebar.warning(
            "All tiers are on. Keyword guesses and judge-written rulings are not the same kind of label."
        )

    view, undated = apply_view(
        df, tier_choice, regime_choice, chosen_years[0], chosen_years[1]
    )
    view = cases_with_guidelines(view, guideline_choice)

    st.title("DOHA security-clearance decisions")
    st.caption("Decision year, not the docket year. A case counts when it lists a selected guideline.")

    if view.empty:
        st.info("Nothing is in this filter. Widen the year, turn a regime back on, or pick a guideline.")
        return

    outcomes = view["outcome"].map(lambda value: value if value in OUTCOMES else "Unresolved")
    plain = outcomes.map(_plain_outcome)
    total = len(view)
    denied = int((outcomes == "DENIED").sum())
    granted = int((outcomes == "GRANTED").sum())
    open_cases = int((plain == "No final ruling").sum())

    one, two, three, four = st.columns(4)
    one.metric("Decisions in view", f"{total:,}")
    two.metric("Denied", f"{denied / total:.0%}" if total else "—")
    three.metric("Granted", f"{granted / total:.0%}" if total else "—")
    four.metric("No outcome", f"{open_cases:,}")
    if undated:
        st.caption(f"{undated:,} decisions in this tier and regime have no usable date, so they are not in the year range.")

    named = outcome_frame(view).dropna(subset=["guideline"])
    named = named[named["guideline"].isin(guideline_choice)].copy()
    named["result"] = named["outcome"].map(_plain_outcome)
    named["concern"] = named["guideline"].map(_concern)
    cases = pd.DataFrame({
        "result": plain,
        "year": view["decision_year"].map(lambda year: None if pd.isna(year) else int(year)),
        "rulebook": view["guideline_regime"].map(lambda key: REGIME_LABELS.get(key, "Unstated")),
    })

    st.header("How these cases ended")
    share = cases.groupby("result", dropna=False).size().reset_index(name="cases")
    ended = (
        alt.Chart(share)
        .mark_arc(innerRadius=68)
        .encode(
            theta=alt.Theta("cases:Q", stack=True),
            color=alt.Color("result:N", title=None, scale=_outcome_scale(), sort=list(OUTCOME_COLORS)),
            tooltip=["result:N", "cases:Q"],
        )
        .properties(height=280, title="Share of cases in this filter")
    )
    by_concern = (
        named.groupby(["concern", "result"], dropna=False)
        .size()
        .reset_index(name="cases")
    )
    concern_order = (
        by_concern.groupby("concern")["cases"].sum().sort_values(ascending=False).index.tolist()
    )
    concerns = (
        alt.Chart(by_concern)
        .mark_bar()
        .encode(
            y=alt.Y("concern:N", title=None, sort=concern_order),
            x=alt.X("cases:Q", title="Decisions", stack="zero"),
            color=alt.Color("result:N", title=None, scale=_outcome_scale()),
            tooltip=["concern:N", "result:N", "cases:Q"],
        )
        .properties(height=max(280, 28 * len(concern_order)), title="Each concern, colored by how the case ended")
    )
    ring, bars = st.columns([1, 2])
    with ring:
        st.altair_chart(ended, width="stretch")
    with bars:
        st.altair_chart(concerns, width="stretch")
    st.caption("A case that raises two concerns is counted under both bars. The ring counts each case once.")

    yearly = (
        cases.dropna(subset=["year"])
        .loc[lambda frame: frame["result"].isin(["Denied", "Granted"])]
        .groupby(["year", "result"])
        .size()
        .reset_index(name="cases")
    )
    over_time = (
        alt.Chart(yearly)
        .mark_line(point=True)
        .encode(
            x=alt.X("year:O", title="Year of the decision"),
            y=alt.Y("cases:Q", title="Decisions"),
            color=alt.Color(
                "result:N",
                title=None,
                scale=alt.Scale(domain=["Denied", "Granted"], range=["#8c3a3a", "#2c6e8a"]),
            ),
            tooltip=["year:O", "result:N", "cases:Q"],
        )
        .properties(height=280, title="Denied and granted, by the year the decision was written")
    )
    by_rule = cases.groupby(["rulebook", "result"]).size().reset_index(name="cases")
    rulebooks = (
        alt.Chart(by_rule)
        .mark_bar()
        .encode(
            y=alt.Y(
                "rulebook:N",
                title=None,
                sort=[REGIME_LABELS[key] for key in REGIMES],
            ),
            x=alt.X("cases:Q", title="Decisions", stack="zero"),
            color=alt.Color("result:N", title=None, scale=_outcome_scale()),
            tooltip=["rulebook:N", "result:N", "cases:Q"],
        )
        .properties(height=180, title="Which rulebook the case was written under")
    )
    st.altair_chart(over_time, width="stretch")
    st.altair_chart(rulebooks, width="stretch")

    st.header("Did the judge side with the person?")
    st.caption("Only rulings that say for or against. A concern with no stated direction is left off.")
    directions = direction_rates(view)
    directions = directions[directions["guideline"].isin(guideline_choice)]
    stated = directions[directions["stated"] > 0].copy()
    if stated.empty:
        st.info("This tier does not record a for or against on any concern.")
    else:
        stated["concern"] = stated["guideline"].map(_concern)
        long = stated.melt(
            id_vars=["concern", "stated"],
            value_vars=["for", "against"],
            var_name="direction",
            value_name="rulings",
        )
        long["direction"] = long["direction"].map({
            "for": "For the person",
            "against": "Against the person",
        })
        ruling_order = stated.sort_values("against", ascending=False)["concern"].tolist()
        chart = (
            alt.Chart(long)
            .mark_bar()
            .encode(
                y=alt.Y("concern:N", title=None, sort=ruling_order),
                x=alt.X("rulings:Q", title="Share of stated rulings", stack="normalize"),
                color=alt.Color(
                    "direction:N",
                    title=None,
                    scale=alt.Scale(
                        domain=["Against the person", "For the person"],
                        range=[DIRECTION_COLORS["Against the person"], DIRECTION_COLORS["For the person"]],
                    ),
                ),
                tooltip=["concern:N", "direction:N", "rulings:Q", "stated:Q"],
            )
            .properties(height=max(240, 32 * stated["concern"].nunique()), title="Redder means the judge more often ruled against the person")
        )
        st.altair_chart(chart, width="stretch")

    st.header("How sure the labels are")
    st.caption("This chart ignores the label-tier filter. Keyword guesses are weaker than a judge's written ruling.")
    tier_base, _ = apply_view(df, "all", regime_choice, chosen_years[0], chosen_years[1])
    coverage = tier_coverage(tier_base)
    tier_order = [TIER_LABELS[tier] for tier in TIERS]
    tier_chart = (
        alt.Chart(coverage)
        .mark_bar(color="#2c6e8a")
        .encode(
            y=alt.Y("label:N", title=None, sort=tier_order),
            x=alt.X("cases:Q", title="Decisions"),
            tooltip=["label:N", "cases:Q", alt.Tooltip("share:Q", title="Share", format=".0%")],
        )
        .properties(height=200, title="Where each decision's label came from")
    )
    st.altair_chart(tier_chart, width="stretch")

    st.header("Before and after cleaning")
    st.caption(
        "Stored values are what the old parser wrote. Cleaned values are what this project re-read. "
        "Both columns are on the same surviving decisions."
    )
    compared = year_disagreement(df)
    differ_share = compared["differ"] / compared["compared"] if compared["compared"] else 0
    st.metric(
        "Decision year differs from the docket year",
        f"{compared['differ']:,}",
        help="The docket year is the filing year in the case number. Charts on this page do not use it.",
    )
    st.caption(
        f"That is {differ_share:.0%} of {compared['compared']:,} decisions that have both years. "
        "Using the docket year would put those decisions in the wrong year."
    )

    outcomes_wide = outcome_comparison(df).melt(
        "outcome", var_name="version", value_name="cases"
    )
    outcomes_wide["result"] = outcomes_wide["outcome"].map(_plain_outcome)
    guidelines_wide = guideline_comparison(df).melt(
        "guideline", var_name="version", value_name="cases"
    )
    guidelines_wide = guidelines_wide[guidelines_wide["guideline"].isin(guideline_choice)].copy()
    guidelines_wide["concern"] = guidelines_wide["guideline"].map(_concern)
    before_after = alt.Scale(
        domain=["Before cleaning", "After cleaning"],
        range=["#9a958c", "#1f4e3d"],
    )
    outcome_chart = (
        alt.Chart(outcomes_wide)
        .mark_bar()
        .encode(
            y=alt.Y("result:N", title=None, sort=list(OUTCOME_COLORS)),
            x=alt.X("cases:Q", title="Decisions"),
            color=alt.Color("version:N", title=None, scale=before_after),
            yOffset="version:N",
            tooltip=["result:N", "version:N", "cases:Q"],
        )
        .properties(height=260, title="Case result, before and after the text was re-read")
    )
    guideline_chart = (
        alt.Chart(guidelines_wide)
        .mark_bar()
        .encode(
            y=alt.Y("concern:N", title=None, sort=[_concern(code) for code in "ABCDEFGHIJKLM"]),
            x=alt.X("cases:Q", title="Decisions that mention it"),
            color=alt.Color("version:N", title=None, scale=before_after),
            yOffset="version:N",
            tooltip=["concern:N", "version:N", "cases:Q"],
        )
        .properties(height=420, title="Concerns mentioned, before and after cleaning")
    )
    st.altair_chart(outcome_chart, width="stretch")
    st.altair_chart(guideline_chart, width="stretch")
    st.caption(
        "Guideline A collapses after cleaning because the old pattern treated paragraph 2, "
        "which almost every decision quotes, as Allegiance to the United States."
    )


if __name__ == "__main__":
    main()
