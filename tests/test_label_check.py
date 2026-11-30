"""Tests for the scoring mode of src/build_label_check.py.

    python tests/test_label_check.py

The rule tests use small in-memory sheets. The last test scores the committed
filled sheet and compares it with the committed results/label_check.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src import build_label_check as L
from tests._harness import run_module

ROOT = Path(__file__).resolve().parents[1]


def sheet(*rows) -> pd.DataFrame:
    """Rows are (case, guideline, stored, correct, direction[, missed])."""
    out = []
    for r in rows:
        out.append({
            "case": r[0], "case_number": f"00-{r[0]:05d}", "regime": "sead4",
            "guideline": f"{r[1]} Name", "stored_direction": r[2],
            "guideline_correct": r[3], "judge_direction": r[4],
            "missed_guidelines": r[5] if len(r) > 5 else "", "notes": "",
        })
    return pd.DataFrame(out)


def test_against_and_y_are_normalised():
    res = L.score_label_check(sheet((1, "E", "AGAINST", "y", "Against")))
    assert res["all_label_accuracy_k"] == 1 and res["all_label_accuracy_n"] == 1


def test_stored_none_with_judge_none_is_correct():
    res = L.score_label_check(sheet((1, "F", "none", "Y", "None")))
    assert res["all_label_accuracy_k"] == 1
    assert res["all_pair_accuracy_n"] == 0


def test_stored_for_judge_against_is_wrong():
    res = L.score_label_check(sheet((1, "F", "FOR", "Y", "AGAINST")))
    assert res["all_label_accuracy_k"] == 0
    assert [r["guideline"] for r in res["wrong_rows"]] == ["F Name"]


def test_stored_none_judge_ruled_is_wrong():
    res = L.score_label_check(sheet((1, "F", "none", "Y", "FOR"), (2, "F", "none", "Y", "AGAINST")))
    assert res["all_label_accuracy_k"] == 0


def test_n_with_blank_direction_is_wrong():
    res = L.score_label_check(sheet((1, "F", "FOR", "N", "")))
    assert res["all_label_accuracy_k"] == 0
    assert res["all_guideline_precision_k"] == 0


def test_fully_blank_row_raises():
    try:
        L.score_label_check(sheet((1, "E", "FOR", "Y", "FOR"), (1, "F", "FOR", "", "")))
    except ValueError:
        return
    raise AssertionError("a fully blank row was scored")


def test_unknown_value_raises():
    for bad in (sheet((1, "E", "FOR", "maybe", "FOR")), sheet((1, "E", "FOR", "Y", "maybe"))):
        try:
            L.score_label_check(bad)
        except ValueError:
            continue
        raise AssertionError("an unknown value was scored")


def test_missed_guideline_makes_case_wrong_but_row_correct():
    res = L.score_label_check(sheet((1, "E", "FOR", "Y", "FOR", "G AGAINST; H FOR"), (1, "F", "FOR", "Y", "FOR")))
    assert res["all_label_accuracy_k"] == 2
    assert res["all_case_accuracy_k"] == 0 and res["all_case_accuracy_n"] == 1
    assert res["all_missed_guidelines"] == 2


def test_n_with_filled_direction_is_read_as_y_and_listed():
    res = L.score_label_check(sheet((1, "F", "none", "N", "FOR"), (2, "E", "FOR", "", "FOR")))
    assert [r["case"] for r in res["overridden_rows"]] == [1, 2]
    assert res["all_guideline_precision_k"] == 2
    assert res["all_label_accuracy_k"] == 1


def test_committed_sheet_matches_committed_json():
    filled = pd.read_csv(ROOT / "Challenge_Data" / "label_check_filled.csv", keep_default_na=False,
                         encoding="utf-8-sig")
    res = L.score_label_check(filled)
    committed = json.loads((ROOT / "results" / "label_check.json").read_text(encoding="utf-8"))
    assert res == json.loads(json.dumps(res)) and res == committed
    assert (res["all_label_accuracy_k"], res["all_label_accuracy_n"]) == (76, 79)


if __name__ == "__main__":
    sys.exit(run_module(globals(), "label check tests"))
