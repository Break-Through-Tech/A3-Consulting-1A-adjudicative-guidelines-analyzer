"""The cached analyzer documents match the schema and the source text, and the page behaves.

    python tests/test_analyzer.py
"""
from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _harness import run_module

from src import schema
from src import pipeline
from src.analyzer_view import (
    case_texts,
    chance_at_issue,
    condition_snippet,
    grouped_conditions,
    guideline_visual_rows,
    guidelines_for_codes,
    load_documents,
    precedent_label,
)

ROOT = Path(__file__).resolve().parents[1]


def _bundle():
    documents = load_documents()
    texts = case_texts([doc["case"]["source_url"] for doc in documents])
    return documents, texts


def test_the_ten_cached_documents_load():
    documents, texts = _bundle()
    assert len(documents) == 10
    assert len(texts) == 10
    numbers = [doc["case"]["case_number"] for doc in documents]
    assert numbers == sorted(numbers)
    for doc in documents:
        assert doc["case"]["source_url"] in texts


def test_each_document_matches_the_schema_and_its_source():
    documents, texts = _bundle()
    for doc in documents:
        full_text = texts[doc["case"]["source_url"]]
        schema.validate(doc, full_text)
        assert doc["case"]["text_length"] == len(full_text)
        for item in doc["conditions"]:
            assert full_text[item["start"]:item["end"]] == item["quote"]


def test_shifting_a_condition_start_fails_validation():
    documents, texts = _bundle()
    doc = copy.deepcopy(documents[0])
    full_text = texts[doc["case"]["source_url"]]
    doc["conditions"][0]["start"] += 1
    found = schema.problems(doc, full_text)
    assert found
    assert any("not the quote" in problem or "offsets" in problem for problem in found)


def test_chance_at_issue_is_the_sum_of_the_two_directions():
    row = {"p_for": 0.2, "p_against": 0.55, "code": "F", "name": "Financial",
           "status": "AGAINST", "tier": "defensible", "at_issue_threshold": 0.4}
    assert chance_at_issue(row) == 0.75
    shown = guidelines_for_codes([row, {**row, "code": "B"}], ["F"])
    assert [item["code"] for item in shown] == ["F"]
    assert guidelines_for_codes([row], []) == []
    visual = guideline_visual_rows(shown)[0]
    assert visual["chance_at_issue"] == 0.75
    assert visual["threshold"] == 0.4


def test_a_hybrid_score_is_a_rank_fusion_score_not_a_percentage():
    shown = precedent_label(1, 0.0326)
    assert shown == "Rank 1. Rank-fusion score 0.033."
    assert "%" not in shown
    assert "similarity" not in shown.lower()


def _condition(text: str, quote: str, context: str, lead_in: str | None = None) -> dict:
    start, c_start = text.index(quote), text.index(context)
    lead = None
    if lead_in is not None:
        l_start = text.index(lead_in)
        lead = {"start": l_start, "end": l_start + len(lead_in), "text": lead_in}
    return {"start": start, "end": start + len(quote), "quote": quote,
            "context": {"start": c_start, "end": c_start + len(context), "text": context}, "lead_in": lead}


def test_a_script_tag_in_the_source_is_escaped():
    text = "Before. See <script>alert(1)</script> here."
    item = _condition(text, "<script>", "See <script>alert(1)</script> here.")
    shown = condition_snippet(text, item, window=8, minimum=0)
    assert "<script>" not in shown
    assert "<mark>&lt;script&gt;</mark>" in shown


def _plain(snippet: str) -> str:
    import html
    import re

    return html.unescape(re.sub("<[^>]+>", "", snippet))


def test_no_condition_snippet_cuts_a_word_and_every_cut_is_marked():
    import re

    documents, texts = _bundle()
    count = 0
    for doc in documents:
        full_text = texts[doc["case"]["source_url"]]
        flat = " ".join(full_text.split())
        for item in doc["conditions"]:
            shown = condition_snippet(full_text, item)
            plain = _plain(shown)
            words = plain.replace("…", " ").split()
            for word in (words[0], words[-1]):
                assert re.search(r"(?<![A-Za-z0-9])" + re.escape(word) + r"(?![A-Za-z0-9])", flat), (
                    doc["case"]["case_number"], item["id"], word)
            assert plain.startswith("…") or not plain[0].islower(), (doc["case"]["case_number"], item["id"])
            assert " ".join(item["context"]["text"].split()) in plain, (doc["case"]["case_number"], item["id"])
            assert "<mark>" in shown
            count += 1
    assert count == sum(len(doc["conditions"]) for doc in documents)


def test_a_short_sentence_gets_whole_neighbours_and_a_cut_gets_an_ellipsis():
    text = "x" * 50 + " middle of a long run. First full one. Short one. Next full one. Then the end of a"
    item = _condition(text, "Short", "Short one.")
    plain = _plain(condition_snippet(text, item, window=40, minimum=30))
    assert plain == "First full one. Short one. Next full one."
    plain = _plain(condition_snippet(text, item, window=8, minimum=30))
    assert plain == "Short one. Next …"
    text = "Alpha one. Beta two words go on."
    item = _condition(text, "two", "Beta two words")
    assert _plain(condition_snippet(text, item, minimum=0)) == "Beta two words …"


def test_a_list_item_shows_its_lead_in_first():
    text = "Intro. The conditions are: (a) one thing; (b) another thing; (c) the last thing."
    item = _condition(text, "(b)", "(b) another thing;", lead_in="The conditions are:")
    plain = _plain(condition_snippet(text, item, minimum=0))
    assert plain.startswith("The conditions are: … (b) another thing;")


def test_repeated_codes_are_grouped_in_first_seen_order():
    doc = {"conditions": [{"code": "AG ¶ 19(c)"}, {"code": "AG ¶ 20(b)"}, {"code": "AG ¶ 19(c)"}]}
    groups = grouped_conditions(doc)
    assert [first["code"] for first, _ in groups] == ["AG ¶ 19(c)", "AG ¶ 20(b)"]
    assert [len(items) for _, items in groups] == [2, 1]


def test_the_app_does_not_call_the_language_model():
    view = (ROOT / "src" / "analyzer_view.py").read_text(encoding="utf-8")
    page = (ROOT / "app" / "analyzer.py").read_text(encoding="utf-8")
    assert "src.llm.client" not in view
    assert "src.llm.client" not in page


def test_a_pdf_runs_through_the_pipeline_and_validates():
    import fitz

    created = fitz.open()
    created.new_page().insert_text(
        (72, 72),
        "FINDINGS OF FACT\nThe applicant owes delinquent debts.\n"
        "CONCLUSIONS OF LAW\nAG 19(a) disqualifying conditions apply.\n",
    )
    pdf = created.tobytes()
    created.close()

    doc, full_text = pipeline.analyze_with_text(
        pdf,
        retrieve=False,
        use_cache=False,
        heads_backend="tfidf",
    )
    schema.validate(doc, full_text)
    assert "FINDINGS OF FACT" in full_text


def test_empty_text_returns_the_no_features_message():
    try:
        pipeline.analyze_with_text("", retrieve=False, use_cache=False)
    except pipeline.NoFeaturesError as exc:
        assert "nothing for the heads to read" in str(exc)
    else:
        raise AssertionError("empty text produced a recommendation")


def test_text_with_headings_but_no_facts_returns_the_no_features_message():
    text = "DISCUSSION\nThe applicant mitigated the concern.\n\nDECISION\nClearance is granted."
    try:
        pipeline.analyze_with_text(text, retrieve=False, use_cache=False)
    except pipeline.NoFeaturesError as exc:
        assert "FINDINGS OF FACT" in str(exc)
    else:
        raise AssertionError("heading-only text produced a recommendation")


PASTED = "The applicant owes delinquent debts and has no repayment plan."
NEW_TEXT_NOTE = "This is new text"


def _page():
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(ROOT / "app" / "analyzer.py"), default_timeout=600).run()


def _analyze(page, text):
    page.text_area[0].set_value(text)
    page.button[0].click()
    return page.run()


def _says_new_text(page):
    return any(NEW_TEXT_NOTE in item.value for item in page.info)


def test_a_new_result_stays_after_a_rerun_and_says_what_it_lacks():
    page = _analyze(_page(), PASTED)
    page.toggle[0].set_value(True)
    page.run()
    assert not page.exception
    assert page.title[0].value == "New decision"
    assert [item.value for item in page.warning] == [pipeline.NO_HEADINGS_WARNING]
    assert _says_new_text(page)
    assert not any("were written by" in item.value for item in page.caption)


def test_picking_a_cached_case_drops_the_new_result():
    page = _analyze(_page(), PASTED)
    number = page.selectbox[0].options[1].split(" ")[0]
    page.selectbox[0].set_value(number)
    page.run()
    assert page.title[0].value == number
    assert not _says_new_text(page)
    assert not page.warning


def test_a_failed_analysis_shows_the_message_and_keeps_the_cached_case():
    page = _analyze(_page(), "")
    assert not page.exception
    assert page.error[0].value == _app().NO_INPUT
    assert page.title[0].value == page.selectbox[0].value


def test_the_page_does_not_show_an_empty_direct_outcome():
    page = _page()
    assert not page.exception
    assert not any("Direct outcome" in item.value for item in page.markdown)


def test_back_to_the_cached_case_drops_the_new_result():
    page = _analyze(_page(), PASTED)
    assert page.title[0].value == "New decision"
    back = [button for button in page.button if button.label == "Back to the cached case"]
    assert back
    back[0].click()
    page.run()
    assert page.title[0].value == page.selectbox[0].value
    assert not _says_new_text(page)
    assert not [button for button in page.button if button.label == "Back to the cached case"]


class _Upload:
    def getvalue(self):
        return b"%PDF"


def test_an_upload_and_a_paste_together_are_refused():
    app = _app()
    assert app.chosen_source(_Upload(), "some text") == (None, app.TWO_INPUTS)
    assert app.chosen_source(None, "  \n ") == (None, app.NO_INPUT)
    assert app.chosen_source(None, "some text") == ("some text", None)
    assert app.chosen_source(_Upload(), "") == (b"%PDF", None)


def _app():
    spec = importlib.util.spec_from_file_location("analyzer_page", ROOT / "app" / "analyzer.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_file_that_is_not_a_pdf_gives_a_message():
    app = _app()
    for data in (b"not a pdf", b""):
        assert app.run_analysis(data) == (None, app.BROKEN_PDF)


def test_a_password_protected_pdf_gives_a_message():
    import fitz

    created = fitz.open()
    created.new_page().insert_text((72, 72), "FINDINGS OF FACT")
    pdf = created.tobytes(encryption=fitz.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="user")
    created.close()
    app = _app()
    assert app.run_analysis(pdf) == (None, app.LOCKED_PDF)


def test_a_pdf_with_no_text_layer_gives_a_message():
    import fitz

    created = fitz.open()
    created.new_page()
    pdf = created.tobytes()
    created.close()
    app = _app()
    assert app.run_analysis(pdf) == (None, app.NO_TEXT_PDF)


def _failing(app, error, source):
    original = pipeline.analyze_with_text

    def fail(*args, **kwargs):
        raise error

    pipeline.analyze_with_text = fail
    try:
        return app.run_analysis(source)
    finally:
        pipeline.analyze_with_text = original


def test_missing_fallback_heads_name_the_command_that_builds_them():
    app = _app()
    original = pipeline.FALLBACK_PATH
    pipeline.FALLBACK_PATH = ROOT / "runs" / "no_such_heads.joblib"
    try:
        result = _failing(app, FileNotFoundError("no heads"), "missing heads input")
    finally:
        pipeline.FALLBACK_PATH = original
    assert result == (None, app.NO_HEADS)
    assert "--fit-fallback" in app.NO_HEADS


def test_other_failures_give_a_message_not_a_traceback():
    app = _app()
    result, problem = _failing(app, OSError("offline"), "offline input")
    assert result is None and problem.startswith(app.NO_MODEL) and "offline" in problem
    result, problem = _failing(app, schema.DocumentError(["bad offset"]), "schema input")
    assert result is None and "schema check" in problem and "bad offset" in problem
    result, problem = _failing(app, RuntimeError("CUDA out of memory"), "memory input")
    assert result is None and "RuntimeError" in problem and "CUDA out of memory" in problem


def test_fallback_probabilities_are_labelled_uncalibrated_and_not_at_issue_reads_plainly():
    app = _app()
    row = {"code": "F", "tier": "defensible", "status": "AGAINST", "p_not_at_issue": 0.1, "p_for": 0.2,
           "p_against": 0.7, "model": pipeline.FALLBACK_MODEL}
    status, numbers = app.guideline_lines(row)
    assert status == "AGAINST · defensible." and "not calibrated" in numbers and "70%" in numbers
    status, numbers = app.guideline_lines({**row, "model": schema.HEADS_RUN})
    assert numbers.startswith("Confidence 70%.")
    status, numbers = app.guideline_lines({**row, "status": "NOT_AT_ISSUE", "tier": "caveat"})
    assert status == "Not at issue · caveat. Less reliable."
    assert numbers.startswith("p(not at issue) 10%.") and "—" not in numbers


if __name__ == "__main__":
    raise SystemExit(run_module(dict(globals()), "analyzer"))
