"""The temporal audit: strata, the trend test, the correction and the clustering.

    python tests/test_temporal_audit.py

These use made-up data, so they need neither the index nor a GPU.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from _harness import run_module  # noqa: E402

from src import temporal_audit as T  # noqa: E402


def _years(per_year: int, first: int = 2008, last: int = 2017) -> np.ndarray:
    return np.repeat(np.arange(first, last + 1), per_year)


def test_regime_and_date_pick_the_stratum():
    d = pd.Timestamp
    assert T.stratum_of("unknown", d("2003-01-01")) == "unknown"
    assert T.stratum_of("directive", d("2004-05-01")) == "directive"
    assert T.stratum_of("sead4", d("2012-05-01")) == "sead4 early"
    assert T.stratum_of("sead4", d("2017-06-08")) == "sead4 late"


def test_the_day_before_sead4_is_still_early():
    assert T.stratum_of("sead4", pd.Timestamp("2017-06-07")) == "sead4 early"


def test_a_missing_date_or_an_odd_regime_has_no_stratum():
    assert T.stratum_of("sead4", pd.NaT) is None
    assert T.stratum_of("other", pd.Timestamp("2010-01-01")) is None


def test_the_year_comes_from_date_never_from_case_year():
    import inspect

    source = inspect.getsource(T.load_cases_with_vectors)
    assert 'frame["date"].dt.year' in source
    assert "case_year" not in source


def test_a_clear_rise_is_detected_with_the_right_slope():
    years = _years(60)
    rng = np.random.default_rng(1)
    y = (rng.random(len(years)) < 0.2 + 0.05 * (years - 2008)).astype(float)
    result = T.trend(years, y)
    assert 3.0 < result["slope_pp"] < 7.0
    assert result["p"] < 0.001 and result["years"] == 10 and result["n"] == 600


def test_a_flat_rate_is_not_flagged():
    years = _years(60)
    rng = np.random.default_rng(2)
    y = (rng.random(len(years)) < 0.5).astype(float)
    result = T.trend(years, y)
    assert abs(result["slope_pp"]) < 1.5 and result["p"] > 0.05


def test_an_outcome_that_never_varies_has_no_trend():
    result = T.trend(_years(20), np.ones(200))
    assert result["slope_pp"] == 0.0 and result["p"] == 1.0


def test_too_few_distinct_years_cannot_rank_as_drift():
    years = np.repeat([2010, 2011, 2012], 50)
    y = np.concatenate([np.zeros(50), np.full(50, 0.5), np.ones(50)])
    result = T.trend(years, y)
    assert result["p"] == 1.0 and result["slope_pp"] == 0.0 and result["years"] == 3


def test_a_falling_rate_gives_a_negative_slope():
    years = _years(80)
    y = (np.random.default_rng(3).random(len(years)) < 0.9 - 0.06 * (years - 2008)).astype(float)
    assert T.trend(years, y)["slope_pp"] < -3.0


def test_benjamini_hochberg_matches_a_worked_example():
    q = T.benjamini_hochberg(np.array([0.01, 0.04, 0.03, 0.2]))
    assert np.allclose(q, [0.04, 0.0533333, 0.0533333, 0.2])


def test_benjamini_hochberg_never_lowers_a_p_value_or_exceeds_one():
    p = np.array([0.001, 0.2, 0.9, 0.5, 0.03])
    q = T.benjamini_hochberg(p)
    assert (q >= p).all() and (q <= 1.0).all()
    assert T.benjamini_hochberg(np.array([])).size == 0


def test_early_and_late_use_the_first_and_last_third_by_year():
    years = np.repeat([2010, 2011, 2012], 3)
    y = np.array([1, 1, 1, 0, 1, 0, 0, 0, 0], dtype=float)
    early, late = T.early_late(years, y)
    assert early == 1.0 and late == 0.0


def test_cluster_count_is_bounded():
    assert T.cluster_count(100) == T.MIN_CLUSTERS
    assert T.cluster_count(10_000_000) == T.MAX_CLUSTERS
    assert T.cluster_count(5_000) == 20


def test_clustering_separates_two_distant_groups_and_repeats():
    rng = np.random.default_rng(4)
    a = rng.normal([1, 0, 0, 0], 0.05, (60, 4))
    b = rng.normal([0, 1, 0, 0], 0.05, (60, 4))
    vectors = np.vstack([a, b]).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    labels, centroids = T.cluster_vectors(vectors, 2)
    assert len(set(labels[:60])) == 1 and len(set(labels[60:])) == 1 and labels[0] != labels[60]
    assert centroids.shape == (2, 4)
    assert (T.cluster_vectors(vectors, 2)[0] == labels).all()


def test_by_year_lists_the_count_and_rate_for_each_year():
    text = T.by_year(np.array([2009, 2009, 2010]), np.array([1.0, 0.0, 1.0]))
    assert text == "2009: 2 at 0.50; 2010: 1 at 1.00"


if __name__ == "__main__":
    raise SystemExit(run_module(dict(globals()), "temporal audit tests"))
