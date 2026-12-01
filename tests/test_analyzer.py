"""The cached analyzer documents match the schema and the source text.

    python tests/test_analyzer.py
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _harness import run_module

from src import schema
from src import pipeline
from src.analyzer_view import case_texts, highlight, load_documents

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


if __name__ == "__main__":
    raise SystemExit(run_module(dict(globals()), "analyzer"))
