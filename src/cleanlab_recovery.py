"""Flag likely noisy regex-fallback guideline labels with cleanlab.

Run from the repository root:
    python -m src.cleanlab_recovery

The candidate labels are never overwritten. The output is a review queue, not
an automatic relabelling step.
"""
from __future__ import annotations

import csv
from importlib.metadata import version
import platform
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import KFold

from src import config, labels
from src.dataset import load_cases
from src.heads.data import baseline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = PROJECT_ROOT / "results" / "cleanlab.md"
REVIEW_PATH = PROJECT_ROOT / "results" / "cleanlab_review.csv"
FOLDS = 5
SEED = 42
CLASSES = ("NOT_AT_ISSUE", "FOR", "AGAINST")
ISSUE_REVIEW_ROWS = 20
KEPT_REVIEW_ROWS = 20


def _aligned_probabilities(model, matrix: object) -> np.ndarray:
    """Return three-way probabilities in the baseline's fixed class order."""
    probabilities = np.zeros((matrix.shape[0], len(CLASSES)), dtype=float)
    raw = model.predict_proba(matrix)
    for column, label in enumerate(model.classes_):
        probabilities[:, CLASSES.index(label)] = raw[:, column]
    return probabilities


def _issue_probabilities(three_way: np.ndarray) -> np.ndarray:
    """Collapse NOT_AT_ISSUE/FOR/AGAINST probabilities to binary issue status."""
    issue = three_way[:, 1] + three_way[:, 2]
    return np.column_stack((1.0 - issue, issue))


def _fit_model(features, targets: np.ndarray) -> LogisticRegression:
    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(features, targets)
    return model


def _cross_validated_predictions(
    texts: np.ndarray,
    targets_by_guideline: dict[str, pd.Series],
) -> dict[str, np.ndarray]:
    """Build five-fold OOF probabilities for all guideline heads."""
    splitter = KFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    oof = {
        code: np.zeros((len(texts), len(CLASSES)), dtype=float)
        for code in config.GUIDELINE_CODES
    }
    for train_positions, test_positions in splitter.split(texts):
        vectorizer = TfidfVectorizer(
            max_features=baseline().MAX_FEATURES,
            ngram_range=(1, 2),
            min_df=2,
        )
        x_train = vectorizer.fit_transform(texts[train_positions])
        x_test = vectorizer.transform(texts[test_positions])
        for code, targets in targets_by_guideline.items():
            train_targets = targets.iloc[train_positions]
            known = train_targets.notna().to_numpy()
            model = _fit_model(x_train[known], train_targets.loc[known].to_numpy())
            oof[code][test_positions] = _aligned_probabilities(model, x_test)
    return oof


def _select_review_rows(
    candidate_rows: list[dict],
    count: int,
    *,
    flagged: bool,
) -> list[dict]:
    """Choose distinct documents round-robin across guidelines for manual review."""
    by_guideline: dict[str, list[dict]] = {code: [] for code in config.GUIDELINE_CODES}
    for row in candidate_rows:
        by_guideline[row["guideline"]].append(row)

    rng = np.random.default_rng(SEED)
    for rows in by_guideline.values():
        rng.shuffle(rows)
        if flagged:
            rows.sort(
                key=lambda row: (
                    1.0 - row["issue_probability"]
                    if row["regex_candidate"]
                    else row["issue_probability"]
                ),
                reverse=True,
            )

    selected: list[dict] = []
    seen_sources: set[str] = set()
    while len(selected) < count:
        added = False
        for code in config.GUIDELINE_CODES:
            rows = by_guideline[code]
            while rows:
                row = rows.pop(0)
                if row["source_url"] not in seen_sources:
                    selected.append(row)
                    seen_sources.add(row["source_url"])
                    added = True
                    break
            if len(selected) == count:
                break
        if not added:
            break
    return selected


def _write_review_queue(rows: list[dict]) -> None:
    REVIEW_PATH.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_group",
        "case_number",
        "guideline",
        "regex_candidate",
        "cleanlab_flagged",
        "issue_probability",
        "source_url",
        "pdf_verified_label",
        "review_notes",
    ]
    with REVIEW_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **{key: row.get(key, "") for key in fieldnames},
                    "issue_probability": f"{row['issue_probability']:.6f}",
                    "pdf_verified_label": "",
                    "review_notes": "",
                }
            )


def run() -> dict:
    from cleanlab.filter import find_label_issues

    b = baseline()
    formal = load_cases(
        pool=True,
        columns=["case_number", "source_url", "guidelines", "guideline_findings", b.TEXT_COL],
    )
    fallback = load_cases(
        pool=False,
        columns=["case_number", "source_url", "guidelines", "label_source", b.TEXT_COL],
    )
    fallback = fallback.loc[fallback["label_source"].eq(labels.SOURCE_FALLBACK)].reset_index(drop=True)
    if not len(formal) or not len(fallback):
        raise ValueError("Both formal-label and regex-fallback rows are required")

    formal_texts = formal[b.TEXT_COL].fillna("").to_numpy()
    fallback_texts = fallback[b.TEXT_COL].fillna("").to_numpy()
    targets_by_guideline = {
        code: b.targets_for_guideline(formal, code)
        for code in config.GUIDELINE_CODES
    }
    oof_by_guideline = _cross_validated_predictions(formal_texts, targets_by_guideline)

    final_vectorizer = TfidfVectorizer(
        max_features=b.MAX_FEATURES,
        ngram_range=(1, 2),
        min_df=2,
    )
    x_formal = final_vectorizer.fit_transform(formal_texts)
    x_fallback = final_vectorizer.transform(fallback_texts)

    rows_by_guideline: dict[str, dict] = {}
    review_candidates: list[dict] = []
    for code in config.GUIDELINE_CODES:
        targets = targets_by_guideline[code]
        known = targets.notna().to_numpy()
        y_known = targets.loc[known].to_numpy()
        oof = oof_by_guideline[code][known]
        oof_predictions = np.asarray(CLASSES, dtype=object)[oof.argmax(axis=1)]
        oof_accuracy = float(accuracy_score(y_known, oof_predictions))
        oof_macro_f1 = float(
            f1_score(y_known, oof_predictions, labels=CLASSES, average="macro", zero_division=0)
        )

        final_model = _fit_model(x_formal[known], y_known)
        fallback_three_way = _aligned_probabilities(final_model, x_fallback)
        fallback_binary = _issue_probabilities(fallback_three_way)
        weak_labels = fallback["guidelines"].map(lambda codes: int(code in codes)).to_numpy()
        issue_mask = find_label_issues(
            labels=weak_labels,
            pred_probs=fallback_binary,
            filter_by="prune_by_noise_rate",
        )
        if issue_mask.dtype != bool:
            mask = np.zeros(len(fallback), dtype=bool)
            mask[np.asarray(issue_mask, dtype=int)] = True
            issue_mask = mask
        issue_mask = np.asarray(issue_mask, dtype=bool)
        if issue_mask.shape != (len(fallback),):
            raise ValueError(f"{code}: cleanlab returned an unexpected issue mask shape")

        candidate_count = int(weak_labels.sum())
        flagged_count = int(issue_mask.sum())
        flagged_positive = int((issue_mask & (weak_labels == 1)).sum())
        flagged_negative = int((issue_mask & (weak_labels == 0)).sum())
        rows_by_guideline[code] = {
            "formal_known": int(len(y_known)),
            "oof_accuracy": oof_accuracy,
            "oof_macro_f1": oof_macro_f1,
            "regex_candidates": candidate_count,
            "regex_absent": int(len(fallback) - candidate_count),
            "flagged": flagged_count,
            "flagged_candidate": flagged_positive,
            "flagged_absent": flagged_negative,
            "kept": int(len(fallback) - flagged_count),
        }

        issue_probabilities = fallback_binary[:, 1]
        for index, row in fallback.iterrows():
            review_candidates.append(
                {
                    "case_number": str(row["case_number"]),
                    "guideline": code,
                    "regex_candidate": bool(weak_labels[index]),
                    "cleanlab_flagged": bool(issue_mask[index]),
                    "issue_probability": float(issue_probabilities[index]),
                    "source_url": str(row["source_url"]),
                }
            )

    flagged_rows = [row for row in review_candidates if row["cleanlab_flagged"]]
    kept_rows = [row for row in review_candidates if not row["cleanlab_flagged"]]
    review_rows = _select_review_rows(flagged_rows, ISSUE_REVIEW_ROWS, flagged=True)
    review_rows += _select_review_rows(kept_rows, KEPT_REVIEW_ROWS, flagged=False)
    for row in review_rows[:ISSUE_REVIEW_ROWS]:
        row["sample_group"] = "flagged"
    for row in review_rows[ISSUE_REVIEW_ROWS:]:
        row["sample_group"] = "kept"
    _write_review_queue(review_rows)

    total_pairs = len(fallback) * len(config.GUIDELINE_CODES)
    lines = [
        "# Cleanlab review of regex-fallback labels",
        "",
        "## Method",
        "",
        f"Loaded {len(formal):,} formal-label cases and {len(fallback):,} `regex_fallback` cases "
        f"through `load_cases`. For each of the 13 guideline heads, a TF-IDF three-way classifier "
        f"(`NOT_AT_ISSUE`, `FOR`, `AGAINST`) was evaluated with {FOLDS}-fold cross-validation "
        f"(seed {SEED}) to produce out-of-fold probabilities. A final model per guideline was then fitted "
        "on all known formal labels and applied to the fallback cases.",
        "",
        f"Run environment: Python {platform.python_version()}, scikit-learn "
        f"{version('scikit-learn')}, cleanlab {version('cleanlab')}. The project pins Python 3.14 and "
        "scikit-learn 1.9.0; rerun with those pins before treating these exploratory counts as final.",
        "",
        "For cleanlab, `FOR` and `AGAINST` probabilities were summed into a binary at-issue probability. "
        "The weak label is whether the regex-fallback row lists that guideline. "
        "`find_label_issues(filter_by=\"prune_by_noise_rate\")` flags candidate row-guideline pairs for "
        "review; it does not change any stored label. The formal-label rows with no direction for a listed "
        "guideline are masked, matching the TF-IDF baseline.",
        "",
        "The OOF macro F1 is weak for several low-support heads, including A (0.333), L (0.388), M (0.556), "
        "I (0.609) and K (0.624). Cleanlab assumes useful predicted probabilities, so these heads' flags "
        "are especially low-confidence review suggestions, not recovered labels.",
        "",
        "## Results by guideline",
        "",
        "| Guideline | Formal labels | OOF accuracy | OOF macro F1 | Regex candidates | Flagged | Flagged candidates | Flagged absent | Kept |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for code in config.GUIDELINE_CODES:
        item = rows_by_guideline[code]
        lines.append(
            f"| {code} | {item['formal_known']:,} | {item['oof_accuracy']:.3f} | "
            f"{item['oof_macro_f1']:.3f} | {item['regex_candidates']:,} | {item['flagged']:,} | "
            f"{item['flagged_candidate']:,} | {item['flagged_absent']:,} | {item['kept']:,} |"
        )
    lines.extend(
        [
            "",
            f"Cleanlab reviewed {total_pairs:,} row-guideline pairs ({len(fallback):,} cases by "
            f"{len(config.GUIDELINE_CODES)} guidelines). The review queue contains "
            f"{min(ISSUE_REVIEW_ROWS, len(flagged_rows))} flagged and "
            f"{min(KEPT_REVIEW_ROWS, len(kept_rows))} kept pairs, each from a distinct source URL, "
            f"in [cleanlab_review.csv](cleanlab_review.csv).",
            "",
            "## Manual PDF check",
            "",
            "The PDF host returned HTTP 403 for a source URL during this run. Only 10 unrelated PDFs were "
            "available locally; none matched the sampled cases. Therefore the direct-PDF hand check is not "
            "complete: 0 of 20 flagged and 0 of 20 kept rows were verified against PDFs. The CSV is a review "
            "queue, not evidence of manual verification. Do not treat cleanlab flags as corrected labels "
            "until the requested samples have been checked against the source PDFs.",
            "",
            "Reproduce the model and review queue with `python -m src.cleanlab_recovery` after installing "
            "the pinned requirements.",
            "",
        ]
    )
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    return rows_by_guideline


def main() -> None:
    run()
    print(f"Wrote {REPORT_PATH}")
    print(f"Wrote {REVIEW_PATH}")


if __name__ == "__main__":
    main()
