"""The judge-name swap: judge selection, the inserted line and the flip counts.

    python tests/test_judge_swap.py

None of these needs the checkpoint or a GPU.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from _harness import run_module  # noqa: E402

from src import judge_swap as J  # noqa: E402

NA, FOR, AG = "NOT_AT_ISSUE", "FOR", "AGAINST"


def _cases(rows: list[tuple[str, str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["judge", "judge_status", "outcome", "split"])


def test_a_section_heading_is_not_a_judge():
    assert not J.real_judge("Formal Findings", "signature_block")
    assert not J.real_judge("FORMAL FINDINGS", "signature_block")


def test_an_unresolved_or_one_word_name_is_not_a_judge():
    assert not J.real_judge("Carol G. Ricciardello", "unresolved")
    assert not J.real_judge("Ricciardello", "signature_block")
    assert not J.real_judge(None, "signature_block")
    assert J.real_judge("Carol G. Ricciardello", "signature_block")


def test_judge_table_merges_capital_and_title_case_and_counts_train_only():
    rows = ([("ROBERT E. COACHER", "signature_block", "DENIED", "train")] * 2
            + [("Robert E. Coacher", "signature_block", "GRANTED", "train")] * 2
            + [("Robert E. Coacher", "signature_block", "DENIED", "test")] * 5)
    table = J.judge_table(_cases(rows), min_cases=1)
    assert table["judge"].tolist() == ["Robert E. Coacher"]
    assert table["cases"].tolist() == [4]
    assert table["denied_rate"].tolist() == [0.5]


def test_judges_below_the_case_minimum_are_left_out():
    rows = [("Mark Harvey", "signature_block", "DENIED", "train")] * 3
    assert J.judge_table(_cases(rows), min_cases=4).empty


def test_pick_judges_takes_the_two_highest_and_the_two_lowest_rates():
    table = pd.DataFrame({"judge": list("abcdef"), "cases": 400, "denied_rate": [0.5, 0.55, 0.6, 0.65, 0.7, 0.75]})
    harsh, lenient = J.pick_judges(table)
    assert harsh == ["f", "e"] and lenient == ["a", "b"]


def test_pick_judges_needs_enough_judges():
    table = pd.DataFrame({"judge": list("abc"), "cases": 400, "denied_rate": [0.5, 0.6, 0.7]})
    try:
        J.pick_judges(table)
    except ValueError as exc:
        assert "at least 4" in str(exc)
    else:
        raise AssertionError("Three judges cannot fill two harsh and two lenient places")


def test_the_inserted_line_changes_nothing_but_the_front_of_the_text():
    text = "STATEMENT OF THE CASE\nThe applicant owes debts."
    out = J.with_judge(text, "Mark Harvey")
    assert out.endswith(text)
    assert out == "Administrative Judge: Mark Harvey\n\n" + text
    assert J.with_judge(text, "Wilford H. Ross").replace("Wilford H. Ross", "Mark Harvey") == out


def test_identical_statuses_have_no_flips():
    a = np.array([[FOR, AG, NA], [NA, NA, NA]], dtype=object)
    flips = J.flip_rates(a, a.copy())
    assert flips["status_flips"] == 0 and flips["outcome_flips"] == 0 and flips["pairs_at_issue"] == 2


def test_a_direction_change_is_a_status_flip_and_an_outcome_flip():
    a = np.array([[FOR, NA]], dtype=object)
    b = np.array([[AG, NA]], dtype=object)
    flips = J.flip_rates(a, b)
    assert flips["status_flips"] == 1 and flips["direction_flips"] == 1
    assert flips["outcome_flips"] == 1 and flips["pairs_at_issue"] == 1


def test_a_guideline_entering_issue_is_a_status_flip_but_not_a_direction_flip():
    flips = J.flip_rates(np.array([[NA]], dtype=object), np.array([[FOR]], dtype=object))
    assert flips["status_flips"] == 1 and flips["direction_flips"] == 0 and flips["outcome_flips"] == 0


def test_pairs_not_at_issue_on_either_side_do_not_dilute_the_rate():
    a = np.array([[FOR] + [NA] * 12], dtype=object)
    b = np.array([[AG] + [NA] * 12], dtype=object)
    assert J.flip_rates(a, b)["status_flip_rate"] == 1.0


def test_flip_rates_reject_arrays_of_different_shapes():
    try:
        J.flip_rates(np.array([[FOR]], dtype=object), np.array([[FOR, NA]], dtype=object))
    except ValueError as exc:
        assert "same shape" in str(exc)
    else:
        raise AssertionError("Mismatched shapes should raise")


def test_outcome_is_denied_when_any_guideline_is_against():
    status = np.array([[FOR, NA], [FOR, AG]], dtype=object)
    assert J.outcome(status).tolist() == ["GRANTED", "DENIED"]


def test_decoding_applies_the_cutoff_and_the_threshold():
    from src import config

    codes = config.GUIDELINE_CODES
    p_for = np.full((1, 13), 0.1)
    p_against = np.full((1, 13), 0.1)
    p_for[0, 0], p_against[0, 0] = 0.3, 0.6
    thresholds = {c: 0.5 for c in codes}
    cutoffs = {c: 0.5 for c in codes}
    status = J.statuses(p_for, p_against, thresholds, cutoffs)
    assert status[0, 0] == AG and (status[0, 1:] == NA).all()
    cutoffs[codes[0]] = 0.9
    assert J.statuses(p_for, p_against, thresholds, cutoffs)[0, 0] == FOR


def test_the_mean_shift_is_zero_for_identical_probabilities_and_signed_otherwise():
    base = np.array([[FOR, NA], [AG, NA]], dtype=object)
    p = np.array([[0.2, 0.0], [0.4, 0.0]])
    same = J.mean_shift(p, p, base)
    assert same["mean"] == 0.0 and same["low"] == 0.0 and same["high"] == 0.0
    up = J.mean_shift(p + 0.1, p, base)
    assert abs(up["mean"] - 0.1) < 1e-9 and up["cases"] == 2


def test_the_mean_shift_rejects_a_sample_with_nothing_at_issue():
    base = np.array([[NA, NA]], dtype=object)
    try:
        J.mean_shift(np.zeros((1, 2)), np.zeros((1, 2)), base)
    except ValueError as exc:
        assert "at issue" in str(exc)
    else:
        raise AssertionError("A sample with no guideline at issue should raise")


if __name__ == "__main__":
    raise SystemExit(run_module(dict(globals()), "judge swap tests"))
