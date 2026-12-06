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
    guideline_visual_rows,
    guidelines_for_codes,
    highlight,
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


def test_a_script_tag_in_the_source_is_escaped():
    text = "see <script>alert(1)</script> here"
    start = text.index("<script>")
    end = start + len("<script>")
    shown = highlight(text, start, end, window=8)
    assert "<script>" not in shown
    assert "<mark>&lt;script&gt;</mark>" in shown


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


def test_a_failed_analysis_shows_the_message_and_no_result():
    page = _analyze(_page(), "")
    assert not page.exception
    assert "nothing for the heads to read" in page.error[0].value
    assert not page.title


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


if __name__ == "__main__":
    raise SystemExit(run_module(dict(globals()), "analyzer"))
