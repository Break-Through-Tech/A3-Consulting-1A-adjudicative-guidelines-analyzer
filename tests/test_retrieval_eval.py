"""Tests for the --score-labels mode of src/query_set.py.

    python tests/test_retrieval_eval.py

The rule tests use small in-memory label sheets. The last tests score the committed
labels file and compare it with the committed results/retrieval_eval.json.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src import query_set as Q
from tests._harness import run_module

ROOT = Path(__file__).resolve().parents[1]


def labels(*queries) -> pd.DataFrame:
    """Each query is (query_id, regime, human flags, rule flags), flags in rank order."""
    rows = []
    for qid, regime, human, rule in queries:
        for rank, (h, r) in enumerate(zip(human, rule), 1):
            rows.append({"query_id": qid, "regime": regime, "rank": rank, "relevant": h,
                         "rule_relevant": r, "query_guidelines": "F, J", "query_findings": "F AGAINST",
                         "query_url": f"https://example.test/{qid}/",
                         "precedent_url": f"https://example.test/{qid}/{rank}/"})
    return pd.DataFrame(rows)


def write_csv(df: pd.DataFrame) -> Path:
    f = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8", newline="")
    df.drop(columns=["rule_relevant"], errors="ignore").to_csv(f, index=False)
    f.close()
    return Path(f.name)


def raises(func, *args, match: str) -> None:
    try:
        func(*args)
    except ValueError as e:
        assert match in str(e), str(e)
        return
    raise AssertionError(f"expected ValueError containing {match!r}")


def test_p5_counts_relevant_hits_in_the_top_five():
    assert Q.precision_and_rr([0, 1, 0, 1, 0]) == (0.4, 0.5)
    assert Q.precision_and_rr([1, 1, 1, 1, 1]) == (1.0, 1.0)


def test_mrr_uses_the_first_relevant_rank():
    assert Q.precision_and_rr([0, 0, 1, 0, 1])[1] == 1 / 3


def test_query_with_no_relevant_hit_gives_mrr_zero():
    assert Q.precision_and_rr([0, 0, 0, 0, 0]) == (0.0, 0.0)


def test_blank_label_raises():
    df = labels(("Q01", "sead4", [1, 0, 0, 0, 0], [0] * 5)).astype({"relevant": str})
    df.loc[2, "relevant"] = ""
    raises(Q.load_relevance_labels, write_csv(df), match="blank relevant labels: Q01 rank 3")


def test_label_other_than_1_or_0_raises():
    df = labels(("Q01", "sead4", [1, 0, 0, 0, 0], [0] * 5)).astype({"relevant": str})
    df.loc[0, "relevant"] = "yes"
    raises(Q.load_relevance_labels, write_csv(df), match="relevant must be 1 or 0")


def test_query_missing_a_rank_raises():
    df = labels(("Q01", "sead4", [1, 0, 0, 0, 0], [0] * 5)).iloc[:4]
    raises(Q.load_relevance_labels, write_csv(df), match="Q01 needs ranks 1 to 5")


def test_unknown_regime_name_raises():
    df = labels(("Q01", "sead-4", [1, 0, 0, 0, 0], [0] * 5))
    raises(Q.load_relevance_labels, write_csv(df), match="Q01 has the regimes")


def test_rule_labels_join_on_query_rank_and_link():
    df = labels(("Q01", "sead4", [1, 0, 0, 0, 0], [0] * 5)).drop(columns=["rule_relevant"])
    tasks = {"Aryan": [{"query_id": "Q01", "candidates": [
        {"rank": r, "source_url": f"https://example.test/Q01/{r}/", "rule_relevant": int(r == 2)}
        for r in range(1, 6)]}]}
    assert Q.attach_rule_labels(df, tasks)["rule_relevant"].tolist() == [0, 1, 0, 0, 0]


def test_rule_labels_with_a_different_link_raise():
    df = labels(("Q01", "sead4", [1, 0, 0, 0, 0], [0] * 5)).drop(columns=["rule_relevant"])
    tasks = {"Aryan": [{"query_id": "Q01", "candidates": [
        {"rank": r, "source_url": "https://example.test/other/", "rule_relevant": 0}
        for r in range(1, 6)]}]}
    raises(Q.attach_rule_labels, df, tasks, match="links a different precedent")


def test_annotated_query_missing_from_the_labels_raises():
    df = labels(("Q01", "sead4", [1, 0, 0, 0, 0], [0] * 5)).drop(columns=["rule_relevant"])
    tasks = {"Aryan": [{"query_id": q, "candidates": [
        {"rank": r, "source_url": f"https://example.test/{q}/{r}/", "rule_relevant": 0}
        for r in range(1, 6)]} for q in ("Q01", "Q02")]}
    raises(Q.attach_rule_labels, df, tasks, match="5 annotated hits have no label, starting with Q02 rank 1")


def test_rows_average_over_their_own_queries():
    res = Q.score_relevance_labels(labels(
        ("Q01", "sead4", [1, 0, 0, 0, 0], [0, 0, 0, 0, 0]),
        ("Q02", "directive", [0, 1, 1, 0, 0], [0, 1, 0, 0, 0]),
    ))
    by = {r["regime"]: r for r in res["rows"]}
    assert by["all"]["queries"] == 2 and by["all"]["human_p5"] == 0.3
    assert by["all"]["human_mrr"] == 0.75 and by["all"]["rule_mrr"] == 0.25
    assert by["sead4"]["human_p5"] == 0.2 and by["sead4"]["rule_mrr"] == 0.0
    assert by["directive"]["human_mrr"] == 0.5 and by["directive"]["rule_p5"] == 0.2
    assert by["unknown"]["queries"] == 0 and by["unknown"]["human_p5"] is None


def test_agreement_counts_matching_hits():
    res = Q.score_relevance_labels(labels(("Q01", "sead4", [1, 1, 0, 0, 0], [1, 0, 0, 0, 1])))
    assert res["agreement"] == {"agree": 3, "hits": 5, "share": 0.6}


def test_query_without_a_dataset_ruling_is_listed():
    df = labels(("Q01", "sead4", [1, 0, 1, 0, 0], [0] * 5), ("Q02", "sead4", [1, 0, 0, 0, 0], [1, 0, 0, 0, 0]))
    gap = Q.missing_dataset_rulings(df, {"https://example.test/Q02/": {"F": "AGAINST"}})
    assert gap == {"queries": ["Q01"], "hits": 5, "human_relevant": 2, "rule_relevant": 0}


def test_a_ruling_on_one_query_guideline_is_enough():
    df = labels(("Q01", "sead4", [1, 0, 0, 0, 0], [1, 0, 0, 0, 0]))
    gap = Q.missing_dataset_rulings(df, {"https://example.test/Q01/": {"F": None, "J": "FOR"}})
    assert gap["queries"] == []


def test_a_ruling_on_another_guideline_does_not_count():
    df = labels(("Q01", "sead4", [1, 0, 0, 0, 0], [0] * 5))
    gap = Q.missing_dataset_rulings(df, {"https://example.test/Q01/": {"E": "AGAINST"}})
    assert gap["queries"] == ["Q01"]


def test_committed_results_match_the_committed_labels():
    out = Path(tempfile.mkdtemp())
    payload = Q.run_score_labels(Q.LABELS_PATH, md_path=out / "e.md", json_path=out / "e.json")
    committed = json.loads((ROOT / "results" / "retrieval_eval.json").read_text(encoding="utf-8"))
    assert payload == committed
    assert (out / "e.md").read_text(encoding="utf-8") == (ROOT / "results" / "retrieval_eval.md").read_text(encoding="utf-8")
    assert (payload["hits"], payload["queries"]) == (250, 50)
    assert payload["dataset_missing_ruling"]["queries"] == ["Q07", "Q20", "Q27", "Q30"]


def test_rule_scores_match_the_hybrid_benchmark_run():
    payload = json.loads((ROOT / "results" / "retrieval_eval.json").read_text(encoding="utf-8"))
    bench = json.loads(Q.BENCHMARK_PATH.read_text(encoding="utf-8"))["hybrid"]
    overall = payload["rows"][0]
    assert round(overall["rule_p5"], 3) == round(bench["precision@5"], 3)
    assert round(overall["rule_mrr"], 3) == round(bench["mrr"], 3)


if __name__ == "__main__":
    sys.exit(run_module(globals(), "retrieval eval tests"))
