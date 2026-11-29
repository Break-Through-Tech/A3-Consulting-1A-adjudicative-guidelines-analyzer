"""Leakage check on the outcome baseline (PROJECT_PLAN.md §11 item 3).

    python tests/test_leakage.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sklearn.metrics import accuracy_score  # noqa: E402

from _harness import run_module  # noqa: E402
from src.dataset import load_cases  # noqa: E402

BASELINE_PATH = Path(__file__).resolve().parents[1] / "notebooks" / "02_baseline.py"

# Frozen test accuracy in updated-baseline-frozen-split.txt.
FROZEN_ACCURACY = 0.824
TOLERANCE = 0.03


def leak_free(accuracy: float) -> bool:
    return abs(accuracy - FROZEN_ACCURACY) <= TOLERANCE


def _baseline():
    """The 02 baseline as a module. Its filename starts with a digit."""
    spec = importlib.util.spec_from_file_location("outcome_baseline_02", BASELINE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_retrained_baseline_is_leak_free():
    """Retrain the 02 baseline on text_features. Takes about 1 to 2 minutes."""
    baseline = _baseline()
    df = load_cases(
        pool=True,
        columns=["case_number", "guideline_regime", "outcome", "text_features", "split"],
    )
    before = len(df)
    df = df[df["outcome"].isin(baseline.KEEP)]
    assert before - len(df) == 38
    assert len(df) == 21921

    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]
    assert len(train) == 15656
    assert len(test) == 3133

    vec, clf = baseline.fit_baseline(train["text_features"], train["outcome"])
    accuracy = accuracy_score(test["outcome"], clf.predict(vec.transform(test["text_features"])))
    print(f"Retrained test accuracy: {accuracy:.3f}")
    assert leak_free(accuracy), f"Accuracy {accuracy:.3f} is not within {TOLERANCE} of {FROZEN_ACCURACY}"


def test_leaked_accuracy_fails():
    # Movement toward 0.957 means verdict text is back in the features.
    assert not leak_free(0.957)


def test_majority_class_accuracy_fails():
    # 0.620 is the majority-class rate, so a broken model fails too.
    assert not leak_free(0.620)


if __name__ == "__main__":
    raise SystemExit(run_module(dict(globals()), "leakage tests"))
