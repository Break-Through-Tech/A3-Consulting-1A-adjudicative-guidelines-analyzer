"""The cleanlab review queue: probabilities, row selection and the file it writes.

    python tests/test_cleanlab_recovery.py

None of these needs cleanlab, which `run()` imports only when it runs.
"""
from __future__ import annotations

import csv
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from _harness import run_module  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from src import cleanlab_recovery as C  # noqa: E402
from src import config  # noqa: E402


def _row(url: str, guideline: str = "F", probability: float = 0.5, candidate: bool = True) -> dict:
    return {"case_number": url[-5:], "guideline": guideline, "regex_candidate": candidate,
            "cleanlab_flagged": True, "issue_probability": probability, "source_url": url}


def test_issue_probability_is_for_plus_against():
    three_way = np.array([[0.7, 0.1, 0.2], [0.0, 0.5, 0.5]])
    binary = C._issue_probabilities(three_way)
    assert np.allclose(binary, [[0.7, 0.3], [0.0, 1.0]])
    assert np.allclose(binary.sum(axis=1), 1.0)


def test_probabilities_keep_the_fixed_class_order_when_a_class_is_missing():
    x = np.array([[0.0], [1.0], [0.1], [0.9]])
    model = LogisticRegression().fit(x, np.array(["NOT_AT_ISSUE", "AGAINST", "NOT_AT_ISSUE", "AGAINST"]))
    probabilities = C._aligned_probabilities(model, np.array([[0.95]]))
    assert probabilities.shape == (1, 3)
    assert probabilities[0, 1] == 0.0                      # FOR never appeared in training
    assert probabilities[0, 2] > probabilities[0, 0]       # AGAINST sits in the third column
    assert abs(probabilities.sum() - 1.0) < 1e-9


def test_review_rows_come_from_distinct_decisions():
    rows = [_row(f"https://example.test/{i % 3}") for i in range(9)]
    picked = C._select_review_rows(rows, 3, flagged=False)
    assert len({r["source_url"] for r in picked}) == len(picked) == 3


def test_review_rows_stop_when_there_are_fewer_decisions_than_requested():
    rows = [_row("https://example.test/a"), _row("https://example.test/a", "E"), _row("https://example.test/b")]
    picked = C._select_review_rows(rows, 5, flagged=True)
    assert len(picked) == 2


def test_review_rows_spread_across_guidelines():
    rows = [_row(f"https://example.test/{g}{i}", g) for g in "FEB" for i in range(4)]
    picked = C._select_review_rows(rows, 3, flagged=False)
    assert sorted(r["guideline"] for r in picked) == ["B", "E", "F"]


def test_flagged_rows_rank_the_least_plausible_label_first():
    rows = [_row("https://example.test/low", probability=0.2, candidate=True),
            _row("https://example.test/high", probability=0.9, candidate=True)]
    assert C._select_review_rows(rows, 1, flagged=True)[0]["source_url"] == "https://example.test/low"
    absent = [_row("https://example.test/low", probability=0.2, candidate=False),
              _row("https://example.test/high", probability=0.9, candidate=False)]
    assert C._select_review_rows(absent, 1, flagged=True)[0]["source_url"] == "https://example.test/high"


def test_selection_repeats_with_the_same_seed():
    rows = [_row(f"https://example.test/{i}", config.GUIDELINE_CODES[i % 13]) for i in range(40)]
    first = C._select_review_rows([dict(r) for r in rows], 10, flagged=False)
    second = C._select_review_rows([dict(r) for r in rows], 10, flagged=False)
    assert [r["source_url"] for r in first] == [r["source_url"] for r in second]


def test_the_review_queue_never_claims_a_pdf_check():
    rows = [{**_row("https://example.test/a"), "sample_group": "flagged", "pdf_verified_label": "FOR",
             "review_notes": "looked right"}]
    original = C.REVIEW_PATH
    with tempfile.TemporaryDirectory() as folder:
        C.REVIEW_PATH = Path(folder) / "review.csv"
        try:
            C._write_review_queue(rows)
            written = list(csv.DictReader(C.REVIEW_PATH.open(encoding="utf-8")))
        finally:
            C.REVIEW_PATH = original
    assert len(written) == 1
    assert written[0]["pdf_verified_label"] == "" and written[0]["review_notes"] == ""
    assert written[0]["issue_probability"] == "0.500000"


def test_the_committed_review_queue_has_twenty_flagged_and_twenty_kept_unverified_rows():
    rows = list(csv.DictReader(original_path().open(encoding="utf-8")))
    assert [r["sample_group"] for r in rows].count("flagged") == C.ISSUE_REVIEW_ROWS
    assert [r["sample_group"] for r in rows].count("kept") == C.KEPT_REVIEW_ROWS
    assert len({r["source_url"] for r in rows[:C.ISSUE_REVIEW_ROWS]}) == C.ISSUE_REVIEW_ROWS
    assert all(r["pdf_verified_label"] == "" for r in rows)


def original_path() -> Path:
    return C.REVIEW_PATH


if __name__ == "__main__":
    raise SystemExit(run_module(dict(globals()), "cleanlab recovery tests"))
