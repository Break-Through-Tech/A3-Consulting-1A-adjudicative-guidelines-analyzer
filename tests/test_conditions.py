"""Guideline F citations, including the ones that must not count.

    python tests/test_conditions.py
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _harness import parametrize, run_module  # noqa: E402
from src import conditions as context_tools  # noqa: E402
from src.conditions import extract  # noqa: E402


def _codes(text, **kwargs):
    return [hit["code"] for hit in extract(text, **kwargs)]


def test_a_real_subparagraph_is_a_condition_and_carries_its_offset():
    text = "The judge applied AG ¶ 19(a) to the debts."
    hits = extract(text)
    assert len(hits) == 1
    hit = hits[0]
    assert hit["code"] == "AG ¶ 19(a)"
    assert hit["kind"] == "disqualifier"
    assert text[hit["start"]:hit["end"]] == "AG ¶ 19(a)"


@parametrize("text,expected", [
    ("AG ¶ 20(b)", "AG ¶ 20(b)"),
    ("ag ¶ 20(B)", "AG ¶ 20(b)"),
    ("AG para 20(b)", "AG ¶ 20(b)"),
    ("AG ¶20(b)", "AG ¶ 20(b)"),
    ("AG ¶¶ 19(e)", "AG ¶ 19(e)"),
    ("AG & 19(a)", "AG ¶ 19(a)"),
    ("¶ 20(a)", "AG ¶ 20(a)"),
    ("paragraph 19(c)", "AG ¶ 19(c)"),
    ("MC 20(a)", "AG ¶ 20(a)"),
    ("MC 20 (b)", "AG ¶ 20(b)"),
    ("FC MC 20(d)", "AG ¶ 20(d)"),
    ("FC DC 19(c)", "AG ¶ 19(c)"),
    ("DC 19(a)", "AG ¶ 19(a)"),
    ("Mitigating Condition 20(c)", "AG ¶ 20(c)"),
    ("bare 20(a) in the analysis", "AG ¶ 20(a)"),
])
def test_citation_forms_land_on_the_closed_list(text, expected):
    hits = extract(text)
    assert [hit["code"] for hit in hits] == [expected]
    quoted = text[hits[0]["start"]:hits[0]["end"]].lower().replace(" ", "")
    assert expected[-4:].replace(" ", "") in quoted


def test_a_list_keeps_each_written_letter_and_a_range_fills_the_gap():
    assert _codes("AG ¶¶ 19(a), 19(c) and 19(g)") == [
        "AG ¶ 19(a)", "AG ¶ 19(c)", "AG ¶ 19(g)",
    ]
    assert _codes("conditions 19(a) and (c)") == ["AG ¶ 19(a)", "AG ¶ 19(c)"]
    assert _codes("MC 20(b)-(d)") == ["AG ¶ 20(b)", "AG ¶ 20(c)", "AG ¶ 20(d)"]
    assert _codes("FCMC 20(a) through (d)") == [
        "AG ¶ 20(a)", "AG ¶ 20(b)", "AG ¶ 20(c)", "AG ¶ 20(d)",
    ]


def test_the_same_condition_cited_twice_keeps_both_positions():
    text = "MC 20(b) applies. Later, MC 20(b) applies again."
    hits = extract(text)
    assert [hit["code"] for hit in hits] == ["AG ¶ 20(b)", "AG ¶ 20(b)"]
    assert hits[0]["start"] != hits[1]["start"]
    assert text[hits[0]["start"]:hits[0]["end"]] == "MC 20(b)"
    assert text[hits[1]["start"]:hits[1]["end"]] == "MC 20(b)"


def test_directive_codes_and_fc_ordinals_are_the_closed_directive_list():
    text = "See Directive ¶ E2.A6.1.3.3 and FC DC 3 and FC MC 1."
    # No regime and no date skips numbered forms. 2005 selects the Directive list.
    hits = extract(text, decided=date(2005, 1, 1))
    assert [(hit["code"], hit["kind"]) for hit in hits] == [
        ("E2.A6.1.3.3", "mitigator"),
        ("E2.A6.1.2.3", "disqualifier"),
        ("E2.A6.1.3.1", "mitigator"),
    ]
    assert hits[0]["sead4"] == "AG ¶ 20(b)"
    assert "sead4" not in hits[1]
    assert hits[2]["sead4"] == "AG ¶ 20(a)"
    assert text[hits[0]["start"]:hits[0]["end"]] == "E2.A6.1.3.3"


@parametrize("text", [
    "AG ¶ 19",
    "AG ¶ 20",
    "AG ¶ 190",
    "AG ¶ 190(a)",
    "AG ¶ 19(z)",
    "AG ¶ 20(h)",
    "AG ¶ 22(a)",
    "E2.A6.1.1",
    "E2.A6.1.2",
    "E2.A6.1.3",
    "E2.A6.1.2.9",
    "E2.A6.1.21",
    "E2.A6.1.3.3.3",
    "DC 7(d)",
    "FC DC 9",
    "Personal Conduct Disqualifying Condition 4",
    "disqualifying conditions and mitigating conditions",
    "",
])
def test_bare_paragraphs_and_invented_codes_do_not_match(text):
    assert extract(text) == []


def test_a_policies_recitation_is_not_a_citation():
    text = "POLICIES AG ¶ 19(a) and AG ¶ 20(b) are the standards.\nThe judge applied AG ¶ 20(d)."
    policies = (0, text.index("The judge"))
    assert _codes(text, policies=policies) == ["AG ¶ 20(d)"]


@parametrize("text,expected", [
    ("AG ¶¶ 20(a), (b), and (c)", ["AG ¶ 20(a)", "AG ¶ 20(b)", "AG ¶ 20(c)"]),
    ("AG ¶¶ 19 (a), (b), and (c) apply", ["AG ¶ 19(a)", "AG ¶ 19(b)", "AG ¶ 19(c)"]),
    ("AG ¶¶ 20(a), (b), or (d)", ["AG ¶ 20(a)", "AG ¶ 20(b)", "AG ¶ 20(d)"]),
    ("AG ¶ 20(a) through 20(d)", ["AG ¶ 20(a)", "AG ¶ 20(b)", "AG ¶ 20(c)", "AG ¶ 20(d)"]),
    ("AG ¶¶ 20(a) - 20(c) do not apply", ["AG ¶ 20(a)", "AG ¶ 20(b)", "AG ¶ 20(c)"]),
    ("AG ¶ 20(a)—(c)", ["AG ¶ 20(a)", "AG ¶ 20(b)", "AG ¶ 20(c)"]),
    ("AG ¶ 20(a) to (c)", ["AG ¶ 20(a)", "AG ¶ 20(b)", "AG ¶ 20(c)"]),
    ("AG ¶¶ 20(a)-(c), and (e)", ["AG ¶ 20(a)", "AG ¶ 20(b)", "AG ¶ 20(c)", "AG ¶ 20(e)"]),
    (
        "AG ¶¶ 20(a)-(b) are potentially applicable: (c) the individual has received counseling",
        ["AG ¶ 20(a)", "AG ¶ 20(b)"],
    ),
    ("mitigated under E2.A6.1.3. 6. The", ["E2.A6.1.3.6"]),
    ("FC MC E2.A6.\n1.3.1 applies", ["E2.A6.1.3.1"]),
])
def test_ranges_lists_and_broken_directive_codes(text, expected):
    assert _codes(text) == expected


@parametrize("text,decided,guidelines,expected", [
    ("Under Guideline F, DC 1 and DC 3 apply.", date(2005, 1, 1), None,
     ["E2.A6.1.2.1", "E2.A6.1.2.3"]),
    ("Under Guideline F, MC 6 applies.", date(2005, 1, 1), None, ["E2.A6.1.3.6"]),
    ("Financial Considerations Mitigating Condition 3 applies.", date(2005, 1, 1), None,
     ["E2.A6.1.3.3"]),
    ("Under Guideline F, MC 1 applies.", date(2010, 1, 1), None, ["AG ¶ 20(a)"]),
    ("Under Guideline F, DC 3 applies.", date(2010, 1, 1), None, ["AG ¶ 19(c)"]),
    ("FC MC 1 applies.", date(2010, 1, 1), None, ["AG ¶ 20(a)"]),
    ("FC DC 3 applies.", date(2005, 1, 1), None, ["E2.A6.1.2.3"]),
    ("MC 1 applies.", date(2005, 1, 1), ["F"], ["E2.A6.1.3.1"]),
])
def test_numbered_forms_follow_the_date_when_no_regime_is_given(text, decided, guidelines, expected):
    assert _codes(text, decided=decided, guidelines=guidelines) == expected


def test_regime_beats_the_date_for_numbered_forms():
    text = "Under Guideline F, MC 2 applies."
    decided = date(2007, 3, 19)
    assert _codes(text, decided=decided, regime="directive") == ["E2.A6.1.3.2"]
    # A sead4 decision already uses lettered AG ¶ codes. Numbered forms there
    # are usually a quotation of the older Directive list, so they are skipped.
    assert _codes(text, decided=decided, regime="sead4") == []
    assert _codes(text, decided=decided, regime="unknown") == []


@parametrize("text,kwargs", [
    ("Under Guideline F, MC 1 applies.", {}),
    ("Under Guideline F, MC 1 applies.", {"decided": date(2006, 11, 1)}),
    ("Under Guideline J, MC 1 applies.", {"decided": date(2005, 1, 1)}),
    (
        "Under Guideline F, debts. Under Guideline J, MC 1 applies.",
        {"decided": date(2005, 1, 1)},
    ),
    ("MC 1 applies.", {"decided": date(2005, 1, 1), "guidelines": ["F", "J"]}),
    ("Under Guideline F, MC 7 applies.", {"decided": date(2005, 1, 1)}),
    ("Under Guideline F, DC 6 applies.", {"decided": date(2005, 1, 1)}),
    ("Under Guideline F, MC 8 applies.", {"decided": date(2010, 1, 1)}),
    ("Washington, DC 20301", {"decided": date(2010, 1, 1), "guidelines": ["F"]}),
])
def test_numbered_forms_that_are_not_guideline_f_conditions(text, kwargs):
    assert extract(text, **kwargs) == []


def test_a_bare_paragraph_picks_up_the_lettered_list_under_it():
    text = (
        "AG ¶ 19. Three are potentially applicable in this case:\n"
        "(a) inability to satisfy debts;\n"
        "(b) unwillingness to satisfy debts regardless of the ability to do so; and\n"
        "(c) a history of not meeting financial obligations."
    )
    hits = extract(text)
    assert [hit["code"] for hit in hits] == ["AG ¶ 19(a)", "AG ¶ 19(b)", "AG ¶ 19(c)"]
    assert [text[hit["start"]:hit["end"]] for hit in hits] == ["(a)", "(b)", "(c)"]


def test_a_lettered_list_survives_a_page_break():
    text = (
        "Five mitigating conditions under AG ¶ 20 are potentially applicable:\n"
        "(a) the behavior happened so long ago, was so infrequent\n"
        "\n7\n\n"
        "(b) the conditions that resulted in the financial problem were largely\n"
        "(c) the person has received or is receiving counseling\n"
        "(d) the individual initiated a good-faith effort; and\n"
        "(e) the individual has a reasonable basis to dispute the debt\n"
    )
    assert _codes(text) == [
        "AG ¶ 20(a)", "AG ¶ 20(b)", "AG ¶ 20(c)", "AG ¶ 20(d)", "AG ¶ 20(e)",
    ]


def test_a_policies_list_under_a_bare_paragraph_is_not_a_citation():
    text = (
        "POLICIES\nAG ¶ 19. The conditions are:\n"
        "(a) inability to satisfy debts;\n"
        "(b) unwillingness to satisfy debts.\n"
        "ANALYSIS The judge applied AG ¶ 20(d)."
    )
    policies = (0, text.index("ANALYSIS"))
    assert _codes(text, policies=policies) == ["AG ¶ 20(d)"]


@parametrize("text", [
    "AG ¶ 19 sets out the conditions. Applicant paid (a) small debt in 2019.",
    "AG ¶ 20 applies. " + ("x" * 500) + "\n(a) the behavior happened so long ago",
    "AG ¶ 20 provides conditions: (h) not a condition letter",
    "AG ¶ 19 and AG ¶ 20 are discussed below.",
    "AG ¶ 190. The following apply: (a) inability to satisfy debts; and (c) a history",
    "¶ 2001 lists: (a) inability to satisfy debts",
])
def test_a_bare_paragraph_does_not_invent_a_list(text):
    assert extract(text) == []


def test_a_dot_before_the_bracket_is_still_the_paragraph():
    text = "Disqualifying Conditions 19.(a)\ninability to satisfy debts; and 19.(c) a history"
    assert _codes(text) == ["AG ¶ 19(a)", "AG ¶ 19(c)"]
    assert _codes("Mitigating Conditions 20.(c) the person has received") == ["AG ¶ 20(c)"]


def test_a_footnote_after_a_numbered_condition_does_not_hide_it():
    text = "Guideline F disqualifying condition (DC) 1 (10)\nand DC 3 (11) apply here."
    assert _codes(text, decided=date(2005, 8, 15), regime="directive") == [
        "E2.A6.1.2.1", "E2.A6.1.2.3",
    ]


def test_search_can_be_limited_to_the_analysis():
    text = "AG ¶ 19(a) in the policies block. ANALYSIS The judge credited AG ¶ 20(b)."
    spans = [(text.index("ANALYSIS"), len(text))]
    hits = extract(text, spans=spans)
    assert [hit["code"] for hit in hits] == ["AG ¶ 20(b)"]
    assert hits[0]["start"] == text.index("AG ¶ 20(b)")



# --- analysis_span: the analysis the segmenter missed --------------------------------

from src.conditions import analysis_span, extract_case  # noqa: E402

FOF = "FINDINGS OF FACT \nApplicant owes $20,000. "
POL = "POLICIES \nAG ¶ 19(a) is one of the conditions that could raise a concern. "
DISC = "Discussion \nI considered AG ¶ 19(a) and AG ¶ 20(b) as most pertinent. "
FORMAL = "FORMAL FINDINGS \nParagraph 1, Guideline F: AGAINST APPLICANT "
CONC = "CONCLUSION \nEligibility is denied. "


def _row(with_policies: bool = True, with_analysis: bool = False) -> dict:
    parts = [FOF] + ([POL] if with_policies else []) + [DISC, FORMAL, CONC]
    text = "".join(parts)
    def span(piece):
        start = text.index(piece)
        return start, start + len(piece)
    row = {"full_text": text, "guidelines": ["F"], "date": None, "guideline_regime": "sead4"}
    for name, piece in (("findings_of_fact", FOF), ("formal_findings", FORMAL), ("conclusions", CONC)):
        row[f"sec_{name}_start"], row[f"sec_{name}_end"] = span(piece)
    row["sec_policies_start"], row["sec_policies_end"] = span(POL) if with_policies else (None, None)
    row["sec_analysis_start"], row["sec_analysis_end"] = span(DISC) if with_analysis else (None, None)
    return row


def test_fallback_finds_an_analysis_under_another_heading():
    row = _row()
    start, end = analysis_span(row)
    assert row["full_text"][start:end] == DISC
    codes = [h["code"] for h in extract_case(row)]
    assert codes == ["AG ¶ 19(a)", "AG ¶ 20(b)"]


def test_without_fallback_the_nov_9_behaviour_is_kept():
    row = _row()
    assert analysis_span(row, fallback=False) is None
    assert extract_case(row, fallback=False) == []


def test_fallback_skips_policies_and_starts_after_findings_when_policies_is_missing():
    row = _row()
    start, _ = analysis_span(row)
    assert start == row["sec_policies_end"]
    bare = _row(with_policies=False)
    start, end = analysis_span(bare)
    assert start == bare["sec_findings_of_fact_end"] and bare["full_text"][start:end] == DISC


def test_a_segmented_analysis_is_used_as_it_is():
    row = _row(with_analysis=True)
    assert analysis_span(row) == (row["sec_analysis_start"], row["sec_analysis_end"])


def test_fallback_refuses_a_row_without_the_section_columns():
    row = _row()
    del row["sec_formal_findings_start"]
    try:
        analysis_span(row)
    except KeyError:
        return
    raise AssertionError("a row without the fallback columns was searched silently")

LISTED = (
    "The debts are listed in the SOR. Four are potentially applicable in this case: \n \n"
    "(a) inability to satisfy debts; \n \n(b) unwillingness to satisfy debts regardless of "
    "the ability to do so; \n\n 7 \n\n(c) a history of not meeting financial obligations, "
    "e.g., credit cards. Applicant paid one debt."
)


def _span(text: str, needle: str) -> tuple[int, int]:
    start = text.index(needle)
    return start, start + len(needle)


def _context(text: str, needle: str) -> str:
    start, end = _span(text, needle)
    c_start, c_end = context_tools.hit_context(text, start, end)
    assert c_start <= start and end <= c_end
    return text[c_start:c_end]


def test_context_of_a_list_item_is_that_item():
    assert _context(LISTED, "(b)") == "(b) unwillingness to satisfy debts regardless of the ability to do so;"
    assert _context(LISTED, "(a)") == "(a) inability to satisfy debts;"


def test_context_does_not_stop_at_e_g():
    assert _context(LISTED, "(c)").endswith("e.g., credit cards.")


def test_context_of_an_inline_citation_is_its_sentence():
    text = "He has debts. Under AG ¶ 20(b), the layoff was beyond his control. He paid none."
    assert _context(text, "AG ¶ 20(b)") == "Under AG ¶ 20(b), the layoff was beyond his control."


def test_context_is_capped_at_a_word_break():
    text = "x " * 600 + "AG ¶ 19(a)" + " y" * 600
    start, end = _span(text, "AG ¶ 19(a)")
    c_start, c_end = context_tools.hit_context(text, start, end, limit=50)
    assert start - 50 <= c_start <= start and end <= c_end <= end + 50
    assert text[c_start] != " " and text[c_end - 1] != " "


def test_lead_in_is_the_sentence_that_opens_the_list():
    for needle in ("(a)", "(b)", "(c)"):
        start, _ = _span(LISTED, needle)
        lead = context_tools.list_lead_in(LISTED, start)
        assert LISTED[lead[0]:lead[1]] == "Four are potentially applicable in this case:", needle


def test_no_lead_in_outside_a_list():
    start, _ = _span(LISTED, "Applicant paid")
    assert context_tools.list_lead_in(LISTED, start) is None
    text = "He has debts. AG ¶ 19(a) applies."
    assert context_tools.list_lead_in(text, text.index("AG")) is None


def test_context_refuses_a_span_outside_the_text():
    try:
        context_tools.hit_context("short", 2, 10)
    except ValueError:
        return
    raise AssertionError("a span past the end was accepted")


def test_extract_case_reads_an_itertuples_row_with_no_analysis():
    """--sample and the coverage report pass these rows, and a tuple has its own .index."""
    import pandas as pd

    frame = pd.DataFrame([_row()])
    row = next(frame.itertuples(index=False))
    assert analysis_span(row) == analysis_span(_row()) is not None
    assert extract_case(row) == extract_case(_row())

    # Negative case: a tuple row with no section columns still finds no analysis.
    bare = next(pd.DataFrame([{"full_text": "AG 20(b)"}]).itertuples(index=False))
    assert analysis_span(bare) is None


def test_condition_problems_flags_bad_codes_spans_and_quotes():
    import pandas as pd
    from src.validate import condition_problems

    text = "ANALYSIS The judge applied AG ¶ 20(b) to the medical debt."
    url = "https://example.com/case-1"
    df = pd.DataFrame([{
        "case_number": "20-00001",
        "source_url": url,
        "full_text": text,
    }])
    cases = pd.DataFrame([{"custom_id": "run-0", "source_url": url}])
    start = text.index("AG ¶ 20(b)")
    end = start + len("AG ¶ 20(b)")

    # Clean baseline: valid code, valid span, exact quote
    kept_ok = pd.DataFrame([{
        "custom_id": "run-0",
        "code": "AG ¶ 20(b)",
        "start": start,
        "end": end,
        "quote": text[start:end],
    }])
    probs_ok = condition_problems(
        df,
        extractor=lambda r: [{"code": "AG ¶ 20(b)", "start": start, "end": end}],
        kept=kept_ok,
        cases=cases,
    )
    assert probs_ok == {"bad_codes": [], "bad_spans": [], "bad_quotes": []}

    # Negative case 1: invented AG ¶ 20(z) code
    probs_code = condition_problems(
        df,
        extractor=lambda r: [{"code": "AG ¶ 20(z)", "start": start, "end": end}],
        kept=kept_ok,
        cases=cases,
    )
    assert len(probs_code["bad_codes"]) == 1
    assert probs_code["bad_codes"][0]["code"] == "AG ¶ 20(z)"

    # Negative case 2: hit whose end is past the text
    probs_span = condition_problems(
        df,
        extractor=lambda r: [{"code": "AG ¶ 20(b)", "start": start, "end": len(text) + 5}],
        kept=kept_ok,
        cases=cases,
    )
    assert len(probs_span["bad_spans"]) == 1
    assert probs_span["bad_spans"][0]["end"] == len(text) + 5

    # Negative case 3: kept LLM quote shifted by one character
    kept_shifted = pd.DataFrame([{
        "custom_id": "run-0",
        "code": "AG ¶ 20(b)",
        "start": start + 1,
        "end": end + 1,
        "quote": text[start:end],
    }])
    probs_quote = condition_problems(
        df,
        extractor=lambda r: [{"code": "AG ¶ 20(b)", "start": start, "end": end}],
        kept=kept_shifted,
        cases=cases,
    )
    assert len(probs_quote["bad_quotes"]) == 1
    assert probs_quote["bad_quotes"][0]["custom_id"] == "run-0"


def test_condition_problems_reads_a_crlf_quote_as_its_lf_text():
    # A core.autocrlf checkout stores the line break inside a quoted CSV field as \r\n.
    import pandas as pd
    from src.validate import condition_problems

    text = "ANALYSIS The judge applied AG ¶ 20(b)\nto the medical debt."
    url = "https://example.com/case-1"
    df = pd.DataFrame([{"case_number": "20-00001", "source_url": url, "full_text": text}])
    cases = pd.DataFrame([{"custom_id": "run-0", "source_url": url}])
    start = text.index("AG ¶ 20(b)")
    end = text.index(" medical")
    crlf_quote = text[start:end].replace("\n", "\r\n")
    assert "\r\n" in crlf_quote

    def problems(offset):
        kept = pd.DataFrame([{"custom_id": "run-0", "code": "AG ¶ 20(b)",
                              "start": start + offset, "end": end + offset, "quote": crlf_quote}])
        return condition_problems(df, extractor=lambda r: [], kept=kept, cases=cases)

    assert problems(0)["bad_quotes"] == []
    shifted = problems(1)["bad_quotes"]
    assert len(shifted) == 1 and shifted[0]["start"] == start + 1


if __name__ == "__main__":
    raise SystemExit(run_module(dict(globals()), "conditions"))
