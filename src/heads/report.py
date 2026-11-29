"""Direction cutoffs, test metrics, curves and the keyword routing baseline.

    python -m src.heads.report

Reads the published ModernBERT-4096 probabilities, calibration.json, the tables
beside them and the judge-ruled targets, so it needs no GPU and no checkpoint.
A pair with no direction (target -100) never enters a metric.
"""
from __future__ import annotations

import json
import re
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
    roc_auc_score,
)

from src import config
from src.dataset import load_cases
from src.heads.data import DEFENSIBLE, GUIDELINES, IGNORE_INDEX, POOL_COLUMNS, TEXT_COL, target_matrix
from src.heads.evaluate import reliability

RESULTS_DIR = config.REPO_ROOT / "results" / "heads"
HEAD_DIR = RESULTS_DIR / "modernbert-4096"
PLOTS_DIR = HEAD_DIR / "plots"
THRESHOLDS_PATH = HEAD_DIR / "direction_thresholds.json"
REPORT_CSV = RESULTS_DIR / "modernbert-4096_report.csv"
REPORT_MD = RESULTS_DIR / "modernbert-4096_report.md"

# The integer targets of target_matrix.
NOT_AT_ISSUE, FOR, AGAINST = 0, 1, 2
REGIMES = ("overall", "sead4", "directive", "unknown")
CUTOFFS = tuple(step / 100 for step in range(5, 96))


def direction_share(p_for: np.ndarray, p_against: np.ndarray) -> np.ndarray:
    """p_against / (p_for + p_against), and 0 where both are 0."""
    p_for = np.asarray(p_for, dtype=float)
    p_against = np.asarray(p_against, dtype=float)
    total = p_for + p_against
    return np.divide(p_against, total, out=np.zeros_like(total), where=total > 0)


def decode(p_for, p_against, threshold: float, cutoff: float) -> np.ndarray:
    """Statuses as integers. A cutoff of 0.5 is schema.decode_status."""
    p_for = np.asarray(p_for, dtype=float)
    p_against = np.asarray(p_against, dtype=float)
    direction = np.where(direction_share(p_for, p_against) > cutoff, AGAINST, FOR)
    return np.where(p_for + p_against < threshold, NOT_AT_ISSUE, direction)


def tune_cutoff(share: np.ndarray, targets: np.ndarray) -> dict:
    """The AGAINST cutoff with the best macro F1 on the FOR and AGAINST pairs.

    Ties go to the cutoff closest to 0.5. With no FOR or no AGAINST pair there
    is nothing to tune, so the cutoff stays 0.5.
    """
    targets = np.asarray(targets)
    directional = (targets == FOR) | (targets == AGAINST)
    share = np.asarray(share, dtype=float)[directional]
    targets = targets[directional]
    n_for, n_against = int((targets == FOR).sum()), int((targets == AGAINST).sum())

    def macro_f1(cutoff: float) -> float:
        predicted = np.where(share > cutoff, AGAINST, FOR)
        return float(f1_score(targets, predicted, labels=[FOR, AGAINST], average="macro", zero_division=0))

    at_half = macro_f1(0.5) if len(targets) else None
    best, best_f1 = 0.5, at_half
    if n_for and n_against:
        scores = {cutoff: macro_f1(cutoff) for cutoff in CUTOFFS}
        best_f1 = max(scores.values())
        tied = [cutoff for cutoff, score in scores.items() if score >= best_f1 - 1e-12]
        best = min(tied, key=lambda cutoff: (round(abs(cutoff - 0.5), 6), cutoff))
    return {
        "against_cutoff": best,
        "val_for": n_for,
        "val_against": n_against,
        "val_macro_f1_at_0_5": at_half,
        "val_macro_f1_tuned": best_f1,
    }


def keyword_hit(text: str, code: str) -> bool:
    """"Guideline F" as written, or the guideline's name in any case."""
    return bool(re.search(rf"\bGuideline {code}\b", text)) or config.GUIDELINE_NAMES[code].lower() in text.lower()


def guideline_metrics(
    targets: np.ndarray,
    p_for: np.ndarray,
    p_against: np.ndarray,
    keyword: np.ndarray,
    threshold: float,
    cutoff: float,
) -> dict:
    """One guideline's numbers on one set of cases. None where a class has no pair."""
    targets = np.asarray(targets)
    known = targets != IGNORE_INDEX
    targets = targets[known]
    p_for = np.asarray(p_for, dtype=float)[known]
    p_against = np.asarray(p_against, dtype=float)[known]
    keyword = np.asarray(keyword, dtype=bool)[known]

    at_issue = targets != NOT_AT_ISSUE
    score = p_for + p_against
    share = direction_share(p_for, p_against)
    n_for, n_against = int((targets == FOR).sum()), int((targets == AGAINST).sum())
    row: dict = {
        "known_pairs": len(targets),
        "at_issue_count": int(at_issue.sum()),
        "for_count": n_for,
        "against_count": n_against,
        "routing_auc": None,
        "direction_auc": None,
        "direction_average_precision": None,
    }
    if at_issue.any() and (~at_issue).any():
        row["routing_auc"] = float(roc_auc_score(at_issue, score))
    if n_for and n_against:
        is_against = targets[at_issue] == AGAINST
        row["direction_auc"] = float(roc_auc_score(is_against, share[at_issue]))
        row["direction_average_precision"] = float(average_precision_score(is_against, share[at_issue]))

    for suffix, used in (("at_0_5", 0.5), ("tuned", cutoff)):
        predicted = decode(p_for, p_against, threshold, used)
        for name, label, count in (("for", FOR, n_for), ("against", AGAINST, n_against)):
            precision = recall = None
            if count:
                precision = float(precision_score(targets == label, predicted == label, zero_division=0))
                recall = float(recall_score(targets == label, predicted == label, zero_division=0))
            row[f"{name}_precision_{suffix}"] = precision
            row[f"{name}_recall_{suffix}"] = recall

    for prefix, predicted_issue in (("model_routing", score >= threshold), ("keyword_routing", keyword)):
        precision = recall = None
        if at_issue.any():
            precision = float(precision_score(at_issue, predicted_issue, zero_division=0))
            recall = float(recall_score(at_issue, predicted_issue, zero_division=0))
        row[f"{prefix}_precision"] = precision
        row[f"{prefix}_recall"] = recall
    return row


def _join(pool: pd.DataFrame, split: str) -> pd.DataFrame:
    """The published probabilities of one split beside their cases, by source_url."""
    probabilities = pd.read_parquet(HEAD_DIR / f"{split}_probabilities.parquet")
    cases = pool.loc[pool["split"].eq(split)]
    joined = probabilities.drop(columns=["case_number", "split"]).merge(
        cases, on="source_url", how="left", validate="one_to_one", indicator=True
    )
    if joined["_merge"].ne("both").any():
        raise ValueError(f"{int(joined['_merge'].ne('both').sum())} {split} probability rows have no pool case")
    return joined.drop(columns="_merge")


def _columns(frame: pd.DataFrame, code: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return tuple(frame[f"{name}_{code}"].to_numpy(dtype=float) for name in ("p_not_at_issue", "p_for", "p_against"))


def _plot_precision_recall(code: str, targets, score, share, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(6, 5))
    known = targets != IGNORE_INDEX
    at_issue = known & (targets != NOT_AT_ISSUE)
    for name, mask, truth, values in (
        ("Routing, at issue", known, targets != NOT_AT_ISSUE, score),
        ("Direction, AGAINST", at_issue, targets == AGAINST, share),
    ):
        y, s = truth[mask], values[mask]
        if y.any() and (~y).any():
            precision, recall, _ = precision_recall_curve(y, s)
            axis.plot(recall, precision, label=f"{name} (AP {average_precision_score(y, s):.3f}, n={len(y):,})")
    axis.set(xlim=(0, 1.02), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision",
             title=f"Guideline {code}, test precision and recall")
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8, loc="lower left")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _plot_reliability(title: str, curves: list, path: Path) -> None:
    """curves holds (label, bins) pairs, with bins as reliability() returns them."""
    figure, axis = plt.subplots(figsize=(6, 5))
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    for label, bins in curves:
        filled = bins.loc[bins["count"] > 0]
        axis.plot(filled["mean_confidence"], filled["accuracy"], marker="o", markersize=4, label=label)
    axis.set(xlim=(0, 1.02), ylim=(0, 1.02), xlabel="Mean confidence", ylabel="Accuracy", title=title)
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8, loc="upper left")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _pooled_reliability(test: pd.DataFrame, targets: np.ndarray, calibration: dict) -> list:
    """All 13 heads pooled, before and after temperature scaling.

    The published probabilities are softmax(logits / T), so softmax(T * log p)
    gives back the unscaled probabilities.
    """
    before, after, truth = [], [], []
    for column, code in enumerate(GUIDELINES):
        known = targets[:, column] != IGNORE_INDEX
        scaled = np.stack(_columns(test, code), axis=1)[known]
        logits = np.log(np.clip(scaled, 1e-300, 1.0)) * calibration[code]["temperature"]
        raw = np.exp(logits - logits.max(axis=1, keepdims=True))
        before.append(raw / raw.sum(axis=1, keepdims=True))
        after.append(scaled)
        truth.append(targets[known, column])
    truth = np.concatenate(truth)
    curves = []
    for name, values in (("Before", before), ("After", after)):
        ece, bins = reliability(np.concatenate(values), truth)
        curves.append((f"{name} scaling, ECE {ece:.4f}", bins))
    return curves


def _cell(value) -> str:
    return "" if value is None or pd.isna(value) else f"{value:.3f}"


def _markdown(report: pd.DataFrame, thresholds: dict, written: list[Path]) -> str:
    columns = [
        ("Guideline", "guideline"), ("Cutoff", "against_cutoff"), ("FOR n", "for_count"),
        ("AGAINST n", "against_count"), ("Routing AUC", "routing_auc"), ("Direction AUC", "direction_auc"),
        ("Direction AP", "direction_average_precision"), ("FOR P at 0.5", "for_precision_at_0_5"),
        ("FOR R at 0.5", "for_recall_at_0_5"), ("FOR P tuned", "for_precision_tuned"),
        ("FOR R tuned", "for_recall_tuned"), ("AGAINST P at 0.5", "against_precision_at_0_5"),
        ("AGAINST R at 0.5", "against_recall_at_0_5"), ("AGAINST P tuned", "against_precision_tuned"),
        ("AGAINST R tuned", "against_recall_tuned"),
    ]
    routing = [
        ("Guideline", "guideline"), ("Regime", "regime"), ("Model precision", "model_routing_precision"),
        ("Model recall", "model_routing_recall"), ("Keyword precision", "keyword_routing_precision"),
        ("Keyword recall", "keyword_routing_recall"),
    ]

    def table(rows: pd.DataFrame, spec: list) -> list[str]:
        lines = ["| " + " | ".join(name for name, _ in spec) + " |", "|" + "---|" * len(spec)]
        for _, row in rows.iterrows():
            cells = []
            for _, column in spec:
                value = row[column]
                cells.append(str(value) if column in ("guideline", "regime") or column.endswith("_count") else _cell(value))
            lines.append("| " + " | ".join(cells) + " |")
        return lines

    defensible = report.loc[report["guideline"].isin(DEFENSIBLE)]
    d = report.loc[report["guideline"].eq("D") & report["regime"].eq("overall")].iloc[0]
    lines = [
        "# ModernBERT-4096 test metrics",
        "",
        "Measured against the judge-ruled labels on the test split. A pair with no direction is left out.",
        "AGAINST is predicted when `p_against / (p_for + p_against)` is above the cutoff. Cutoffs are tuned on val.",
        "",
        f"D's FOR recall is {_cell(d['for_recall_at_0_5'])} at 0.5 and {_cell(d['for_recall_tuned'])} at its tuned "
        f"cutoff of {thresholds['D']['against_cutoff']:.2f}, on {d['for_count']} test FOR pairs.",
        "",
        "## Defensible guidelines, overall",
        "",
        *table(defensible.loc[defensible["regime"].eq("overall")], columns),
        "",
        "## Routing beside the keyword baseline",
        "",
        *table(defensible, routing),
        "",
        "## Files this script writes",
        "",
        *(f"- `{path.relative_to(config.REPO_ROOT).as_posix()}`" for path in written),
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    pool = load_cases(pool=True, columns=[*POOL_COLUMNS, "source_url"])
    val, test = _join(pool, "val"), _join(pool, "test")
    val_targets, test_targets = target_matrix(val), target_matrix(test)
    calibration = json.loads((HEAD_DIR / "calibration.json").read_text(encoding="utf-8"))
    bins = pd.read_csv(RESULTS_DIR / "modernbert-4096_calibration.csv")
    published = pd.read_csv(RESULTS_DIR / "modernbert-4096.csv").set_index(["regime", "guideline"])
    texts = test[TEXT_COL].fillna("").tolist()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    thresholds, rows, plots = {}, [], []
    for column, code in enumerate(GUIDELINES):
        _, val_for, val_against = _columns(val, code)
        thresholds[code] = tune_cutoff(direction_share(val_for, val_against), val_targets[:, column])
        cutoff = thresholds[code]["against_cutoff"]
        _, p_for, p_against = _columns(test, code)
        threshold = float(calibration[code]["at_issue_threshold"])
        keyword = np.array([keyword_hit(text, code) for text in texts])
        targets = test_targets[:, column]

        for regime in REGIMES:
            mask = np.ones(len(test), dtype=bool) if regime == "overall" else test["guideline_regime"].eq(regime).to_numpy()
            row = {
                "regime": regime,
                "guideline": code,
                "tier": "defensible" if code in DEFENSIBLE else "caveat",
                "at_issue_threshold": threshold,
                "against_cutoff": cutoff,
                **guideline_metrics(targets[mask], p_for[mask], p_against[mask], keyword[mask], threshold, cutoff),
            }
            # The model's routing precision and recall by regime are already published.
            if (regime, code) in published.index and row["at_issue_count"]:
                row["model_routing_precision"] = published.loc[(regime, code), "routing_precision"]
                row["model_routing_recall"] = published.loc[(regime, code), "routing_recall"]
            if regime == "overall":
                row["ece_before"] = calibration[code]["test_ece_before"]
                row["ece_after"] = calibration[code]["test_ece_after"]
            rows.append(row)

        if code in DEFENSIBLE:
            path = PLOTS_DIR / f"pr_{code}.png"
            _plot_precision_recall(code, targets, p_for + p_against, direction_share(p_for, p_against), path)
            plots.append(path)
            curves = []
            for stage in ("before", "after"):
                stage_bins = bins.loc[bins["guideline"].eq(code) & bins["stage"].eq(stage)]
                ece = calibration[code][f"test_ece_{stage}"]
                curves.append((f"{stage.title()} scaling, ECE {ece:.4f}", stage_bins))
            path = PLOTS_DIR / f"reliability_{code}.png"
            _plot_reliability(f"Guideline {code}, test reliability", curves, path)
            plots.append(path)

    pooled = PLOTS_DIR / "reliability_pooled.png"
    _plot_reliability("All 13 heads pooled, test reliability", _pooled_reliability(test, test_targets, calibration), pooled)
    plots.append(pooled)

    report = pd.DataFrame(rows)
    written = [THRESHOLDS_PATH, REPORT_CSV, REPORT_MD, *plots]
    THRESHOLDS_PATH.write_text(json.dumps(thresholds, indent=2) + "\n", encoding="utf-8")
    report.to_csv(REPORT_CSV, index=False)
    REPORT_MD.write_text(_markdown(report, thresholds, written), encoding="utf-8")
    print(f"Wrote {len(written)} files under {RESULTS_DIR}")
    for code, entry in thresholds.items():
        print(f"  {code}: cutoff {entry['against_cutoff']:.2f} (val FOR {entry['val_for']}, AGAINST {entry['val_against']})")


if __name__ == "__main__":
    main()
