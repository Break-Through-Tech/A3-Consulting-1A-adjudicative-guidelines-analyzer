"""The mitigator labels, and a baseline head on frozen embeddings.

The head the project reports is src.mitigator_finetune. This one writes to
results/mitigator/frozen/.

    python -m src.mitigator --embeddings results/heads/modernbert-4096/mitigator_embeddings.npz

The features are the ModernBERT-4096 embeddings of `text_features`. The labels
come from src.conditions, which reads the analysis and conclusions. Those
sections hold the verdict, so they are labels, never features. The split is the
one stored beside the embeddings. Fit on train, choose on val, report test once.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from src import conditions, config
from src.heads.report import CUTOFFS, REGIMES

CLASSES = tuple(f"AG ¶ 20({letter})" for letter in "abcde")
# Counted and reported. They get no class.
REPORTED_ONLY = ("AG ¶ 20(f)", "AG ¶ 20(g)")
C_VALUES = (0.01, 0.1, 1, 10)
SCORES = ("precision", "recall", "f1", "average_precision", "auc")
OUT_DIR = config.REPO_ROOT / "results" / "mitigator" / "frozen"
# The "Label source" text of both READMEs.
LABEL_SOURCE = (
    "The labels are the Guideline F mitigating conditions a decision names, read by `src.conditions` from",
    "the analysis and conclusions. A positive means the condition was named there, whether the judge quoted",
    "it, applied it or rejected it. It does not mean the condition mitigated.",
    "A Directive code counts as its SEAD-4 equivalent when it has one.",
)


def case_codes(hits: list[dict]) -> set[str]:
    """The SEAD-4 mitigator codes among one case's hits.

    A Directive code with no SEAD-4 equivalent maps to nothing.
    """
    codes = set()
    for hit in hits:
        if hit["kind"] != "mitigator":
            continue
        code = hit["code"] if hit["code"].startswith("AG ¶ 20(") else hit.get("sead4")
        if code:
            codes.add(code)
    return codes


def mitigator_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Five 0 or 1 labels per case, and the counts to report.

    `df` is conditions._f_cases(). A case with no Guideline F citation at all
    gives no label, so it is dropped and counted. A case that cites only other
    conditions stays, with five zeros.
    """
    counts = {"cases": len(df), "dropped_no_citation": 0, **{code: 0 for code in REPORTED_ONLY}}
    rows = []
    for row in df.to_dict("records"):
        hits = conditions.extract_case(row)
        if not hits:
            counts["dropped_no_citation"] += 1
            continue
        codes = case_codes(hits)
        for code in REPORTED_ONLY:
            counts[code] += code in codes
        rows.append({
            "source_url": row["source_url"],
            "guideline_regime": row["guideline_regime"],
            **{code: int(code in codes) for code in CLASSES},
        })
    return pd.DataFrame(rows, columns=["source_url", "guideline_regime", *CLASSES]), counts


def load_embeddings(path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """(source_url and split per row, float32 vectors in the same row order)."""
    with np.load(path) as arrays:
        missing = [name for name in ("source_url", "split", "embedding") if name not in arrays.files]
        if missing:
            raise ValueError(f"{path} has no {', '.join(missing)} array")
        index = pd.DataFrame({"source_url": arrays["source_url"], "split": arrays["split"]})
        embedding = arrays["embedding"].astype(np.float32)
    if len(embedding) != len(index):
        raise ValueError(f"{path} has {len(embedding)} embeddings for {len(index)} source_url values")
    return index, embedding


def join(labels: pd.DataFrame, index: pd.DataFrame, embedding: np.ndarray) -> tuple[pd.DataFrame, np.ndarray, int]:
    """The labelled cases that have an embedding, joined on source_url.

    Returns the cases, their vectors and the count of labelled cases dropped.
    """
    cases = labels.merge(
        index.assign(row=np.arange(len(index))), on="source_url", how="inner", validate="one_to_one"
    )
    vectors = embedding[cases["row"].to_numpy()]
    return cases.drop(columns="row"), vectors, len(labels) - len(cases)


def tune_cutoff(probability: np.ndarray, truth: np.ndarray) -> float:
    """The probability cutoff with the best F1. Ties go to the one closest to 0.5.

    With no positive or no negative there is nothing to tune, so it stays 0.5.
    """
    if truth.all() or not truth.any():
        return 0.5
    scores = {cutoff: f1_score(truth, probability > cutoff, zero_division=0) for cutoff in CUTOFFS}
    best = max(scores.values())
    tied = [cutoff for cutoff, score in scores.items() if score >= best - 1e-12]
    return min(tied, key=lambda cutoff: (round(abs(cutoff - 0.5), 6), cutoff))


def fit(x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray) -> list[dict]:
    """One logistic regression per class, with C and the cutoff chosen on val."""
    fitted = []
    for column, code in enumerate(CLASSES):
        truth = y_val[:, column].astype(bool)
        best = None
        for c in C_VALUES:
            model = LogisticRegression(C=c, max_iter=2000, class_weight="balanced")
            model.fit(x_train, y_train[:, column])
            probability = model.predict_proba(x_val)[:, 1]
            score = float(average_precision_score(truth, probability))
            if best is None or score > best["val_average_precision"]:
                best = {"class": code, "model": model, "C": c, "val_average_precision": score,
                        "probability": probability}
        probability = best.pop("probability")
        best["cutoff"] = tune_cutoff(probability, truth)
        best["val_f1"] = float(f1_score(truth, probability > best["cutoff"], zero_division=0))
        fitted.append(best)
    return fitted


def _class_metrics(truth: np.ndarray, probability: np.ndarray, cutoff: float) -> dict:
    """One class on one set of cases. None where there is nothing to measure."""
    positives = int(truth.sum())
    row = {"cases": len(truth), "positives": positives, **{name: None for name in SCORES}}
    if positives:
        predicted = probability > cutoff
        row["precision"] = float(precision_score(truth, predicted, zero_division=0))
        row["recall"] = float(recall_score(truth, predicted, zero_division=0))
        row["f1"] = float(f1_score(truth, predicted, zero_division=0))
        row["average_precision"] = float(average_precision_score(truth, probability))
        if positives < len(truth):
            row["auc"] = float(roc_auc_score(truth, probability))
    return row


def metrics(
    y: np.ndarray,
    probability: np.ndarray,
    cutoffs: list[float],
    split: np.ndarray,
    regime: np.ndarray,
) -> pd.DataFrame:
    """Every class and the macro average, on val and test, overall and by regime.

    The macro average is over the classes that have a value.
    """
    rows = []
    for part in ("val", "test"):
        for name in REGIMES:
            mask = split == part
            if name != "overall":
                mask = mask & (regime == name)
            block = []
            for column, code in enumerate(CLASSES):
                scored = _class_metrics(y[mask, column].astype(bool), probability[mask, column], cutoffs[column])
                block.append({"split": part, "regime": name, "class": code, **scored})
            macro = {"split": part, "regime": name, "class": "macro", "cases": int(mask.sum()), "positives": None}
            for score in SCORES:
                values = [row[score] for row in block if row[score] is not None]
                macro[score] = float(np.mean(values)) if values else None
            rows += [*block, macro]
    table = pd.DataFrame(rows)
    table["positives"] = table["positives"].astype("Int64")
    return table


def _readme(counts: dict, class_counts: dict, table: pd.DataFrame) -> str:
    def cell(value) -> str:
        return "" if pd.isna(value) else f"{value:.3f}"

    lines = [
        "# Mitigator baseline on frozen embeddings",
        "",
        "This is not the reported head. That one is `src.mitigator_finetune`, described in `../README.md`.",
        "",
        "    python -m src.mitigator --embeddings results/heads/modernbert-4096/mitigator_embeddings.npz",
        "",
        "## Label source",
        "",
        *LABEL_SOURCE,
        "Those sections hold the verdict, so they are labels, never features. The features are the",
        "ModernBERT-4096 embeddings of `text_features`.",
        "",
        "## Counts",
        "",
        f"- Embeddings loaded: {counts['embeddings']:,}",
        f"- Guideline F cases: {counts['cases']:,}",
        f"- Dropped, no Guideline F citation: {counts['dropped_no_citation']:,}",
        f"- Dropped, no embedding: {counts['dropped_no_embedding']:,}",
        f"- Cases used: {counts['used']:,} (train {counts['train']:,}, val {counts['val']:,},"
        f" test {counts['test']:,})",
        *(f"- Cases citing `{code}`, a class: {count:,}" for code, count in class_counts.items()),
        *(f"- Cases citing `{code}`, no class: {counts[code]:,}" for code in REPORTED_ONLY),
        "",
        "The `20(f)` and `20(g)` counts are over every case with a citation.",
        "",
        "## Test metrics by regime",
        "",
        "A blank cell means there is nothing to measure. The macro average is over the classes with a value.",
        "`metrics.csv` has these and the val rows. `thresholds.json` has each class's C and cutoff.",
        "",
        "| Regime | Class | Cases | Positives | Precision | Recall | F1 | AP | AUC |",
        "|" + "---|" * 9,
    ]
    for _, row in table.loc[table["split"].eq("test")].iterrows():
        positives = "" if pd.isna(row["positives"]) else f"{row['positives']:,}"
        cells = [row["regime"], row["class"], f"{row['cases']:,}", positives, *(cell(row[s]) for s in SCORES)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embeddings", type=Path, required=True)
    args = parser.parse_args(argv)

    index, embedding = load_embeddings(args.embeddings)
    labels, counts = mitigator_labels(conditions._f_cases())
    cases, x, counts["dropped_no_embedding"] = join(labels, index, embedding)
    y = cases[list(CLASSES)].to_numpy()
    split = cases["split"].to_numpy()
    train, val = split == "train", split == "val"
    counts.update(embeddings=len(index), used=len(cases))
    counts.update({part: int((split == part).sum()) for part in ("train", "val", "test")})
    class_counts = {code: int(cases[code].sum()) for code in CLASSES}

    fitted = fit(x[train], y[train], x[val], y[val])
    probability = np.column_stack([entry["model"].predict_proba(x)[:, 1] for entry in fitted])
    table = metrics(
        y, probability, [entry["cutoff"] for entry in fitted], split, cases["guideline_regime"].to_numpy()
    )
    thresholds = {
        entry["class"]: {name: entry[name] for name in ("C", "cutoff", "val_average_precision", "val_f1")}
        for entry in fitted
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_DIR / "metrics.csv", index=False)
    (OUT_DIR / "thresholds.json").write_text(
        json.dumps(thresholds, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "README.md").write_text(_readme(counts, class_counts, table), encoding="utf-8")

    for name, count in {**counts, **class_counts}.items():
        print(f"{name}: {count:,}")
    print(f"Wrote metrics.csv, thresholds.json and README.md to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
