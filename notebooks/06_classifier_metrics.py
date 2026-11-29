"""Report ModernBERT-4096 classifier metrics, calibration and routing.

Run from the repository root:
    python notebooks\\06_classifier_metrics.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src import labels
from src.dataset import load_cases
from src.heads.data import DEFENSIBLE, GUIDELINES, baseline

HEAD_DIR = PROJECT_ROOT / "results" / "heads" / "modernbert-4096"
RESULTS_DIR = PROJECT_ROOT / "results" / "heads"
TEST_COLUMNS = [
    "source_url",
    "split",
    "guideline_regime",
    "guidelines",
    "guideline_findings",
    "text_features",
]
N_BINS = 15


def _reliability(
    probabilities: np.ndarray,
    targets: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == targets
    edges = np.linspace(0.0, 1.0, N_BINS + 1)
    bins = np.clip(np.digitize(confidence, edges[1:-1], right=True), 0, N_BINS - 1)
    counts = np.bincount(bins, minlength=N_BINS)
    mean_confidence = np.full(N_BINS, np.nan)
    accuracy = np.full(N_BINS, np.nan)
    ece = 0.0
    for index in range(N_BINS):
        in_bin = bins == index
        if in_bin.any():
            mean_confidence[index] = confidence[in_bin].mean()
            accuracy[index] = correct[in_bin].mean()
            ece += counts[index] / len(targets) * abs(
                accuracy[index] - mean_confidence[index]
            )
    return float(ece), mean_confidence, accuracy, counts


def _load_test_data() -> tuple[pd.DataFrame, dict[str, dict], dict[str, float]]:
    cases = load_cases(pool=True, columns=TEST_COLUMNS)
    cases = cases.loc[cases["split"].eq("test")].reset_index(drop=True)
    if cases["source_url"].duplicated().any():
        raise ValueError("Test source_url values must be unique")

    probabilities = pd.read_parquet(HEAD_DIR / "test_probabilities.parquet")
    if probabilities["source_url"].duplicated().any():
        raise ValueError("Published test probabilities contain duplicate source_url values")
    if probabilities["split"].ne("test").any():
        raise ValueError("Published head probabilities must contain only test rows")

    probabilities = probabilities.drop(columns=["case_number", "split"])
    test = cases.merge(
        probabilities,
        on="source_url",
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    missing = int(test["_merge"].ne("both").sum())
    if missing:
        raise ValueError(f"Published head probabilities are missing {missing} test cases")
    test = test.drop(columns="_merge")

    with (HEAD_DIR / "calibration.json").open(encoding="utf-8") as file:
        calibration = json.load(file)
    thresholds = {
        code: float(calibration[code]["at_issue_threshold"])
        for code in GUIDELINES
    }
    return test, calibration, thresholds


def _calculate_metrics(
    test: pd.DataFrame,
    thresholds: dict[str, float],
) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]]]:
    base = baseline()
    routes = test["text_features"].fillna("").map(
        lambda text: set(labels.fallback_labels(text, None))
    )
    per_head: dict[str, dict[str, np.ndarray]] = {}
    rows: list[dict[str, object]] = []
    regimes = list(dict.fromkeys(test["guideline_regime"].dropna().tolist()))
    if test["guideline_regime"].isna().any():
        regimes.append(None)

    for code in GUIDELINES:
        targets = base.targets_for_guideline(test, code)
        known = targets.notna().to_numpy()
        y_true = targets.loc[known].to_numpy()
        probabilities = test.loc[
            :, [f"p_not_at_issue_{code}", f"p_for_{code}", f"p_against_{code}"]
        ].to_numpy(dtype=float)
        predictions = base.decode_predictions(probabilities[known], thresholds[code])
        routed = np.asarray([code in found for found in routes], dtype=bool)[known]
        per_head[code] = {
            "known": known,
            "y_true": y_true,
            "probabilities": probabilities,
            "predictions": predictions,
            "routed": routed,
        }

        for regime in regimes:
            if regime is None:
                regime_mask = test["guideline_regime"].isna().to_numpy()
                regime_name = "missing"
            else:
                regime_mask = test["guideline_regime"].eq(regime).to_numpy()
                regime_name = str(regime)
            mask = known & regime_mask
            if not mask.any():
                continue
            positions = np.flatnonzero(mask)
            y_regime = targets.loc[mask]
            known_positions = np.flatnonzero(known)
            positions_in_known = np.searchsorted(known_positions, positions)
            y_pred = predictions[positions_in_known]
            prob = probabilities[mask]
            y_issue = y_regime.to_numpy() != "NOT_AT_ISSUE"
            route_pred = np.asarray([code in routes.iloc[pos] for pos in positions])
            metrics = base.classification_metrics(y_regime, y_pred, prob)
            metrics.update(
                {
                    "regime": regime_name,
                    "guideline": code,
                    "tier": "defensible" if code in DEFENSIBLE else "caveat",
                    "test_rows": int(regime_mask.sum()),
                    "known_pairs": int(mask.sum()),
                    "keyword_routing_precision": float(
                        precision_score(y_issue, route_pred, zero_division=0)
                    ),
                    "keyword_routing_recall": float(
                        recall_score(y_issue, route_pred, zero_division=0)
                    ),
                    "keyword_routing_f1": float(
                        f1_score(y_issue, route_pred, zero_division=0)
                    ),
                }
            )
            rows.append(metrics)

    for regime in regimes:
        if regime is None:
            regime_mask = test["guideline_regime"].isna().to_numpy()
            regime_name = "missing"
        else:
            regime_mask = test["guideline_regime"].eq(regime).to_numpy()
            regime_name = str(regime)
        all_true: list[str] = []
        all_predicted: list[str] = []
        all_probabilities: list[np.ndarray] = []
        all_routed: list[bool] = []
        for code in GUIDELINES:
            result = per_head[code]
            known = result["known"]
            mask = known & regime_mask
            positions = np.flatnonzero(mask)
            known_positions = np.flatnonzero(known)
            positions_in_known = np.searchsorted(known_positions, positions)
            all_true.extend(result["y_true"][positions_in_known].tolist())
            all_predicted.extend(result["predictions"][positions_in_known].tolist())
            all_probabilities.extend(result["probabilities"][mask])
            all_routed.extend(
                code in routes.iloc[pos] for pos in positions
            )
        if not all_true:
            continue
        y = pd.Series(all_true)
        y_issue = y.to_numpy() != "NOT_AT_ISSUE"
        aggregate = baseline().classification_metrics(
            y,
            np.asarray(all_predicted),
            np.asarray(all_probabilities),
        )
        aggregate.update(
            {
                "regime": regime_name,
                "guideline": "ALL",
                "tier": "all",
                "test_rows": int(regime_mask.sum()),
                "known_pairs": len(y),
                "keyword_routing_precision": float(
                    precision_score(y_issue, all_routed, zero_division=0)
                ),
                "keyword_routing_recall": float(
                    recall_score(y_issue, all_routed, zero_division=0)
                ),
                "keyword_routing_f1": float(
                    f1_score(y_issue, all_routed, zero_division=0)
                ),
            }
        )
        rows.append(aggregate)
    return pd.DataFrame(rows), per_head


def _plot_reliability(
    per_head: dict[str, dict[str, np.ndarray]],
    calibration: dict[str, dict],
) -> None:
    codes = [*DEFENSIBLE, "pooled"]
    figure, axes = plt.subplots(3, 3, figsize=(14, 13), sharex=True, sharey=True)
    for axis, code in zip(axes.flat, codes):
        if code == "pooled":
            y_values = []
            raw_probabilities = []
            calibrated_probabilities = []
            for guideline in DEFENSIBLE:
                result = per_head[guideline]
                known = result["known"]
                y_values.extend(result["y_true"].tolist())
                calibrated = result["probabilities"][known]
                temperature = float(calibration[guideline]["temperature"])
                raw_logits = np.log(np.clip(calibrated, 1e-15, 1.0)) * temperature
                raw = np.exp(raw_logits - raw_logits.max(axis=1, keepdims=True))
                raw /= raw.sum(axis=1, keepdims=True)
                raw_probabilities.extend(raw)
                calibrated_probabilities.extend(calibrated)
            targets = np.asarray(
                [baseline().CLASSES.index(label) for label in y_values],
                dtype=np.int64,
            )
            before = np.asarray(raw_probabilities)
            after = np.asarray(calibrated_probabilities)
            title = "Pooled defensible heads"
        else:
            result = per_head[code]
            known = result["known"]
            labels_for_head = result["y_true"]
            targets = np.asarray(
                [baseline().CLASSES.index(label) for label in labels_for_head],
                dtype=np.int64,
            )
            after = result["probabilities"][known]
            temperature = float(calibration[code]["temperature"])
            raw_logits = np.log(np.clip(after, 1e-15, 1.0)) * temperature
            before = np.exp(raw_logits - raw_logits.max(axis=1, keepdims=True))
            before /= before.sum(axis=1, keepdims=True)
            title = f"Guideline {code}"

        for probabilities, name, color in (
            (before, "Before", "tab:orange"),
            (after, "After", "tab:blue"),
        ):
            ece, confidence, accuracy, counts = _reliability(probabilities, targets)
            nonempty = counts > 0
            axis.plot(
                confidence[nonempty],
                accuracy[nonempty],
                marker="o",
                linewidth=1.4,
                markersize=3,
                color=color,
                label=f"{name} ECE {ece:.3f}",
            )
        axis.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
        axis.set_title(title)
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8, loc="best")

    for axis in axes[-1, :]:
        axis.set_xlabel("Mean confidence")
    for axis in axes[:, 0]:
        axis.set_ylabel("Accuracy")
    figure.suptitle("ModernBERT-4096 reliability on the test split", fontsize=15)
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    figure.savefig(RESULTS_DIR / "modernbert-4096_reliability.png", dpi=180)
    plt.close(figure)


def _plot_precision_recall(
    per_head: dict[str, dict[str, np.ndarray]],
    thresholds: dict[str, float],
) -> None:
    columns = 4
    rows = math.ceil(len(GUIDELINES) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(16, 4 * rows), squeeze=False)
    for axis, code in zip(axes.flat, GUIDELINES):
        result = per_head[code]
        y_true = result["y_true"] != "NOT_AT_ISSUE"
        probabilities = result["probabilities"][result["known"]]
        scores = probabilities[:, 1] + probabilities[:, 2]
        if y_true.any() and (~y_true).any():
            precision, recall, _ = precision_recall_curve(y_true, scores)
            average_precision = average_precision_score(y_true, scores)
            axis.plot(recall, precision, color="tab:blue", linewidth=1.5)
            threshold = thresholds[code]
            selected = scores >= threshold
            point_precision = precision_score(y_true, selected, zero_division=0)
            point_recall = recall_score(y_true, selected, zero_division=0)
            axis.scatter(
                [point_recall],
                [point_precision],
                color="tab:red",
                s=24,
                label=f"val threshold {threshold:.3f}",
                zorder=3,
            )
            axis.set_title(f"{code}: AP {average_precision:.3f}")
            axis.legend(fontsize=8)
        else:
            axis.set_title(f"{code}: no positive and negative pair")
        axis.set_xlim(0, 1.02)
        axis.set_ylim(0, 1.02)
        axis.set_xlabel("Recall")
        axis.set_ylabel("Precision")
        axis.grid(alpha=0.2)
    for axis in axes.flat[len(GUIDELINES):]:
        axis.remove()
    figure.suptitle(
        "ModernBERT-4096 at-issue precision-recall curves (test); "
        "markers show validation-selected thresholds",
        fontsize=14,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(RESULTS_DIR / "modernbert-4096_precision_recall.png", dpi=180)
    plt.close(figure)


def _write_report(metrics: pd.DataFrame, test_rows: int) -> None:
    summary = metrics.loc[metrics["guideline"].eq("ALL")].set_index("regime")
    fields = [
        ("Accuracy", "accuracy"),
        ("Macro F1", "macro_f1"),
        ("Micro F1", "micro_f1"),
        ("At-issue F1", "routing_f1"),
        ("At-issue AP", "routing_average_precision"),
        ("Keyword routing precision", "keyword_routing_precision"),
        ("Keyword routing recall", "keyword_routing_recall"),
        ("Keyword routing F1", "keyword_routing_f1"),
    ]
    report_lines = [
        "# ModernBERT-4096 classifier metrics",
        "",
        f"Test probabilities are joined to the frozen test pool by `source_url` "
        f"({test_rows:,} test rows). Metrics below aggregate known "
        "(case, guideline) pairs; the full per-guideline metrics are in "
        "`modernbert-4096_metrics_by_regime.csv`.",
        "",
        "Thresholds were selected on validation data. The at-issue PR curves "
        "evaluate test data and mark those fixed validation thresholds. "
        "Temperature scaling is per head; reliability curves include the eight "
        "defensible heads and their pooled curve.",
        "",
        "| Regime | " + " | ".join(label for label, _ in fields) + " |",
        "|---|" + "|".join("---:" for _ in fields) + "|",
    ]
    for regime in ("sead4", "directive", "unknown", "missing"):
        if regime not in summary.index:
            continue
        values = [
            f"{float(summary.loc[regime, column]):.3f}"
            for _, column in fields
        ]
        report_lines.append(f"| {regime} | " + " | ".join(values) + " |")

    label_check_path = PROJECT_ROOT / "Challenge_Data" / "label_check.csv"
    label_check = pd.read_csv(label_check_path)
    completed = int(
        label_check[["guideline_correct", "judge_direction"]]
        .notna()
        .all(axis=1)
        .sum()
    )
    report_lines.extend(
        [
            "",
            "## Label-check accuracy",
            "",
            f"Pending: {completed}/{len(label_check)} rows currently have both "
            "the stored-label correctness and judge direction filled in. "
            "The measured accuracy and 95% interval cannot be reported until "
            "the label-check rows are completed and scored.",
            "",
            "## Figures",
            "",
            "- `modernbert-4096_reliability.png`",
            "- `modernbert-4096_precision_recall.png`",
            "",
        ]
    )
    (RESULTS_DIR / "modernbert-4096_metrics.md").write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    test, calibration, thresholds = _load_test_data()
    metrics, per_head = _calculate_metrics(test, thresholds)
    metrics.to_csv(RESULTS_DIR / "modernbert-4096_metrics_by_regime.csv", index=False)
    _plot_reliability(per_head, calibration)
    _plot_precision_recall(per_head, thresholds)
    _write_report(metrics, len(test))
    print(f"Scored {len(test):,} test rows.")
    print(f"Metrics and figures written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
