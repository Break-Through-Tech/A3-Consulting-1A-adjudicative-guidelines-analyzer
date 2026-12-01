"""Helpers for composed and directly-trained outcome prediction."""
from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report

from src.schema import GUIDELINE_CODES, decode_status


OUTCOME_CLASSES = ("DENIED", "GRANTED")
DIRECTION_CLASSES = ("NOT_AT_ISSUE", "FOR", "AGAINST")
DIRECTIONS = ("FOR", "AGAINST")


def compose_outcome(predictions: Mapping[str, str]) -> str:
    """Return DENIED if any guideline head predicts AGAINST, otherwise GRANTED."""
    return "DENIED" if "AGAINST" in predictions.values() else "GRANTED"


def compose_outcomes(predictions_by_guideline: Mapping[str, Iterable[str]]) -> np.ndarray:
    """Compose one outcome array from a mapping of guideline-code to predictions."""
    arrays = {code: np.asarray(values, dtype=object) for code, values in predictions_by_guideline.items()}
    if not arrays:
        raise ValueError("At least one guideline prediction is required")
    lengths = {len(values) for values in arrays.values()}
    if len(lengths) != 1:
        raise ValueError("All guideline prediction arrays must have the same length")
    length = lengths.pop()
    result = np.full(length, "GRANTED", dtype=object)
    for values in arrays.values():
        result[values == "AGAINST"] = "DENIED"
    return result


def compose_published_heads(
    test_urls: pd.Series,
    probabilities: pd.DataFrame,
    thresholds: Mapping[str, float],
    against_cutoffs: Mapping[str, float] | None = None,
) -> dict[str, np.ndarray]:
    """Decode published test probabilities, matched to cases by source_url."""
    required = {
        "source_url",
        "split",
        *(f"p_{direction}_{code}" for code in GUIDELINE_CODES for direction in ("for", "against")),
    }
    missing_columns = required - set(probabilities.columns)
    if missing_columns:
        raise ValueError(f"Published head probabilities are missing columns: {sorted(missing_columns)}")
    if test_urls.isna().any() or test_urls.astype(str).str.strip().eq("").any():
        raise ValueError("Test source_url values must be non-empty")
    if test_urls.duplicated().any():
        raise ValueError("Test source_url values must be unique")
    if probabilities["source_url"].isna().any() or probabilities["source_url"].duplicated().any():
        raise ValueError("Published head source_url values must be non-empty and unique")
    if probabilities["split"].ne("test").any():
        raise ValueError("Published head probabilities must contain only test rows")
    missing_thresholds = set(GUIDELINE_CODES) - set(thresholds)
    if missing_thresholds:
        raise ValueError(f"Missing at-issue thresholds for guidelines: {sorted(missing_thresholds)}")
    if against_cutoffs is not None:
        missing_cutoffs = set(GUIDELINE_CODES) - set(against_cutoffs)
        if missing_cutoffs:
            raise ValueError(f"Missing against cutoffs for guidelines: {sorted(missing_cutoffs)}")

    joined = pd.DataFrame({"source_url": test_urls.to_numpy()}).merge(
        probabilities,
        on="source_url",
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    unmatched = joined["_merge"].ne("both")
    if unmatched.any():
        raise ValueError(f"Published head probabilities are missing {int(unmatched.sum())} test cases")

    predictions: dict[str, np.ndarray] = {}
    for code in GUIDELINE_CODES:
        p_for = joined[f"p_for_{code}"].to_numpy(dtype=float)
        p_against = joined[f"p_against_{code}"].to_numpy(dtype=float)
        if not np.isfinite(p_for).all() or not np.isfinite(p_against).all():
            raise ValueError(f"Published head probabilities for Guideline {code} must be finite")
        threshold = float(thresholds[code])
        against_cutoff = 0.5 if against_cutoffs is None else float(against_cutoffs[code])
        predictions[code] = np.asarray(
            [
                decode_status(float(for_prob), float(against_prob), threshold, against_cutoff)
                for for_prob, against_prob in zip(p_for, p_against)
            ],
            dtype=object,
        )
    return predictions


def outcome_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, object]:
    report = classification_report(
        y_true,
        y_pred,
        labels=list(OUTCOME_CLASSES),
        output_dict=True,
        zero_division=0,
    )
    return {
        "n_cases": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "denied_precision": float(report["DENIED"]["precision"]),
        "denied_recall": float(report["DENIED"]["recall"]),
        "denied_f1": float(report["DENIED"]["f1-score"]),
        "denied_support": int(report["DENIED"]["support"]),
        "granted_precision": float(report["GRANTED"]["precision"]),
        "granted_recall": float(report["GRANTED"]["recall"]),
        "granted_f1": float(report["GRANTED"]["f1-score"]),
        "granted_support": int(report["GRANTED"]["support"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
    }
