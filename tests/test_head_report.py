"""The head report: direction cutoffs, masked pairs and the keyword baseline.

    python tests/test_head_report.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from _harness import run_module  # noqa: E402

from src import config, schema  # noqa: E402
from src.heads import report as R  # noqa: E402

STATUS = {R.NOT_AT_ISSUE: "NOT_AT_ISSUE", R.FOR: "FOR", R.AGAINST: "AGAINST"}


def test_a_cutoff_of_half_matches_decode_status():
    values = [0.0, 0.1, 0.2, 0.25, 0.4, 0.5, 0.7]
    pairs = [(f, a) for f in values for a in values]
    p_for, p_against = np.array(pairs).T
    for threshold in (0.0, 0.3, 0.5, 1.01):
        ours = [STATUS[int(v)] for v in R.decode(p_for, p_against, threshold, 0.5)]
        theirs = [schema.decode_status(f, a, threshold) for f, a in pairs]
        assert ours == theirs, threshold


def test_a_different_cutoff_changes_the_direction():
    """The negative case for the one above: 0.5 is not ignored."""
    assert STATUS[int(R.decode([0.45], [0.55], 0.3, 0.5)[0])] == "AGAINST"
    assert STATUS[int(R.decode([0.45], [0.55], 0.3, 0.6)[0])] == "FOR"


def test_the_tuner_keeps_half_without_an_against_pair():
    share = np.array([0.6, 0.8, 0.9])
    entry = R.tune_cutoff(share, np.array([R.FOR, R.FOR, R.FOR]))
    assert entry["against_cutoff"] == 0.5
    assert (entry["val_for"], entry["val_against"]) == (3, 0)


def test_the_tuner_moves_the_cutoff_when_val_calls_for_it():
    share = np.array([0.60, 0.70, 0.90, 0.95])
    targets = np.array([R.FOR, R.FOR, R.AGAINST, R.AGAINST])
    entry = R.tune_cutoff(share, targets)
    assert 0.70 <= entry["against_cutoff"] < 0.90
    assert entry["against_cutoff"] == 0.70  # the tied cutoff closest to 0.5
    assert entry["val_macro_f1_tuned"] == 1.0 > entry["val_macro_f1_at_0_5"]


def test_a_masked_pair_never_enters_a_metric():
    targets = np.array([R.NOT_AT_ISSUE, R.FOR, R.AGAINST, R.AGAINST])
    p_for = np.array([0.05, 0.7, 0.1, 0.6])
    p_against = np.array([0.05, 0.1, 0.8, 0.3])
    keyword = np.array([False, True, True, False])
    clean = R.guideline_metrics(targets, p_for, p_against, keyword, 0.3, 0.5)

    masked = R.guideline_metrics(
        np.append(targets, [R.IGNORE_INDEX] * 2),
        np.append(p_for, [0.99, 0.0]),
        np.append(p_against, [0.0, 0.99]),
        np.append(keyword, [True, True]),
        0.3,
        0.5,
    )
    assert masked == clean and clean["known_pairs"] == 4

    entry = R.tune_cutoff(np.array([0.2, 0.8, 0.99]), np.array([R.FOR, R.AGAINST, R.IGNORE_INDEX]))
    assert (entry["val_for"], entry["val_against"]) == (1, 1)


def test_a_class_with_no_pair_is_blank_not_zero():
    row = R.guideline_metrics(
        np.array([R.NOT_AT_ISSUE, R.AGAINST]),
        np.array([0.1, 0.1]),
        np.array([0.1, 0.8]),
        np.array([False, True]),
        0.3,
        0.5,
    )
    assert row["for_count"] == 0
    assert row["for_precision_at_0_5"] is None and row["for_recall_tuned"] is None
    assert row["direction_auc"] is None
    assert row["against_recall_at_0_5"] == 1.0


def test_the_keyword_match_fires_on_the_letter_and_the_name():
    assert R.keyword_hit("alleged under Guideline F of the SOR", "F")
    assert R.keyword_hit("concerns about financial considerations remain", "F")


def test_the_keyword_match_stays_quiet_otherwise():
    for code in config.GUIDELINE_CODES:
        assert not R.keyword_hit("the guidelines for foreign travel", code), code
    assert not R.keyword_hit("see guideline f", "F")  # the letter form is case-sensitive
    assert not R.keyword_hit("Guideline FF", "F")


if __name__ == "__main__":
    raise SystemExit(run_module(dict(globals()), "head report"))
