"""The final metrics page must match the files it is built from.

    python tests/test_final_metrics.py

Every classifier, routing, outcome and mitigator cell in results/final_metrics.md is
recomputed from the committed CSVs and compared as text.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402
from _harness import run_module  # noqa: E402

from src import config  # noqa: E402

RESULTS = config.REPO_ROOT / "results"
PAGE = RESULTS / "final_metrics.md"
OUTCOME_NAMES = {
    "ModernBERT-4096 composed (0.5 direction cutoff)": "composed_modernbert_4096_0_5",
    "ModernBERT-4096 composed (tuned direction cutoffs)": "composed_modernbert_4096_tuned",
    "TF-IDF composed": "composed_tfidf",
    "TF-IDF direct": "direct_tfidf",
}


def _num(x, digits: int = 3) -> str:
    return "n/a" if pd.isna(x) else f"{x:.{digits}f}"


def _count(x) -> str:
    return "n/a" if pd.isna(x) else f"{int(x):,}"


def _prf(p, r) -> str:
    if pd.isna(p) or pd.isna(r):
        return "n/a/n/a/n/a"
    f1 = 0.0 if p + r == 0 else 2 * p * r / (p + r)
    return f"{p:.3f}/{r:.3f}/{f1:.3f}"


def _table(lines: list[str], heading: str) -> list[list[str]]:
    start = next(i for i, line in enumerate(lines) if line.startswith(heading))
    rows: list[list[str]] = []
    for line in lines[start:]:
        if line.startswith("|"):
            if not line.startswith("|---"):
                rows.append([cell.strip() for cell in line.strip("|").split("|")])
        elif rows:
            break
    return rows[1:]


def mismatches(text: str) -> list[str]:
    """Rows of the page that differ from the CSVs, as short descriptions."""
    lines = text.split("\n")
    report = pd.read_csv(RESULTS / "heads" / "modernbert-4096_report.csv").set_index(["guideline", "regime"])
    outcome = pd.read_csv(config.REPO_ROOT / "composed_vs_direct_outcome_by_regime.csv")
    mitigator = pd.read_csv(RESULTS / "mitigator" / "metrics.csv")
    mitigator = mitigator[mitigator["split"] == "test"]
    found: list[str] = []

    for g, _, reg, known, counts, at_issue, cutoff, _ in _table(lines, "### Counts"):
        x = report.loc[(g, reg)]
        expected = (f"{_count(x.known_pairs)}", f"{_count(x.at_issue_count)} / {_count(x.for_count)} / "
                    f"{_count(x.against_count)}", _num(x.at_issue_threshold), _num(x.against_cutoff))
        if (known, counts, at_issue, cutoff) != expected:
            found.append(f"counts {g} {reg}")
    for g, _, reg, *cells in _table(lines, "### Ranking"):
        x = report.loc[(g, reg)]
        expected = [_num(x.routing_auc), _num(x.direction_auc), _num(x.direction_average_precision),
                    _prf(x.for_precision_at_0_5, x.for_recall_at_0_5),
                    _prf(x.against_precision_at_0_5, x.against_recall_at_0_5),
                    _prf(x.for_precision_tuned, x.for_recall_tuned),
                    _prf(x.against_precision_tuned, x.against_recall_tuned)]
        if cells != expected:
            found.append(f"ranking {g} {reg}")
    for g, reg, n, model, keyword in _table(lines, "## Routing"):
        x = report.loc[(g, reg)]
        expected = (_count(x.at_issue_count),
                    f"{_num(x.model_routing_precision)}/{_num(x.model_routing_recall)}",
                    f"{_num(x.keyword_routing_precision)}/{_num(x.keyword_routing_recall)}")
        if (n, model, keyword) != expected:
            found.append(f"routing {g} {reg}")
    for reg, method, n, acc, denied, granted, macro in _table(lines, "## Composed vs. direct"):
        x = outcome[(outcome["regime"] == reg) & (outcome["method"] == OUTCOME_NAMES[method])].iloc[0]
        expected = (_count(x.n_cases), _num(x.accuracy),
                    f"{x.denied_precision:.3f}/{x.denied_recall:.3f}/{x.denied_f1:.3f}",
                    f"{x.granted_precision:.3f}/{x.granted_recall:.3f}/{x.granted_f1:.3f}", _num(x.macro_f1))
        if (n, acc, denied, granted, macro) != expected:
            found.append(f"outcome {reg} {method}")
    for reg, name, cases, positives, *cells in _table(lines, "Test metrics by regime"):
        x = mitigator[(mitigator["regime"] == reg) & (mitigator["class"] == name)].iloc[0]
        expected = [_count(x.cases), _count(x.positives), _num(x.precision), _num(x.recall), _num(x.f1),
                    _num(x.average_precision), _num(x.auc)]
        if [cases, positives, *cells] != expected:
            found.append(f"mitigator {reg} {name}")
    return found


def test_every_table_is_read():
    lines = PAGE.read_text(encoding="utf-8").splitlines()
    sizes = {h: len(_table(lines, h)) for h in ("### Counts", "### Ranking", "## Routing", "## Composed vs. direct",
                                              "Test metrics by regime")}
    assert sizes == {"### Counts": 52, "### Ranking": 52, "## Routing": 52, "## Composed vs. direct": 16,
                     "Test metrics by regime": 24}


def test_every_table_cell_matches_its_source_file():
    assert mismatches(PAGE.read_text(encoding="utf-8")) == []


def test_a_changed_cell_is_caught():
    text = PAGE.read_text(encoding="utf-8")
    assert "| B | defensible | overall | 0.996 | 0.805 |" in text
    tampered = text.replace("| B | defensible | overall | 0.996 | 0.805 |", "| B | defensible | overall | 0.996 | 0.905 |")
    assert mismatches(tampered) == ["ranking B overall"]


def test_a_changed_outcome_accuracy_is_caught():
    text = PAGE.read_text(encoding="utf-8")
    marker = "| overall | ModernBERT-4096 composed (tuned direction cutoffs) | 3,133 | 0.831 |"
    assert marker in text
    tampered = text.replace(marker, marker.replace("0.831", "0.851"))
    assert mismatches(tampered) == ["outcome overall ModernBERT-4096 composed (tuned direction cutoffs)"]


def test_the_page_opens_with_the_label_check_accuracy():
    first = PAGE.read_text(encoding="utf-8").split("\n")[2]
    assert "96.2% (76 of 79)" in first and "89.4% to 98.7%" in first


if __name__ == "__main__":
    raise SystemExit(run_module(dict(globals()), "final metrics tests"))
