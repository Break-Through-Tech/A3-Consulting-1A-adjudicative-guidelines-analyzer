"""The mitigator head: ModernBERT fine-tuned on which of AG ¶ 20(a) to 20(e) a decision names.

    python -m src.mitigator_finetune --train    # train, save the model, write the results
    python -m src.mitigator_finetune            # score the saved model, write the results

The model starts from the guideline checkpoint at src.heads.infer.checkpoint_path()
and gets one linear layer with five outputs. The guideline checkpoint is only read.
Cases, labels, split and input text are the ones src.mitigator uses. Train on
train, choose the epoch and the cutoffs on val, report test once.

The saved model is runs/mitigator/mitigator_modernbert.pt, about 600 MB and not in
git. Training takes about two and a quarter hours on an 8 GB laptop GPU.

Every run also fits two baselines on the same cases, the frozen head of
src.mitigator and a word count model, and writes them to comparison.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from src import conditions, config, mitigator
from src.heads import data, infer
from src.heads.model import mean_pool

CHECKPOINT = config.REPO_ROOT / "runs" / "mitigator" / "mitigator_modernbert.pt"
EMBEDDINGS = config.REPO_ROOT / "results" / "heads" / "modernbert-4096" / "mitigator_embeddings.npz"
OUT_DIR = config.REPO_ROOT / "results" / "mitigator"
CLASSES = mitigator.CLASSES
BASE_MODEL = "answerdotai/ModernBERT-base"

MAX_LENGTH = 4096
EPOCHS, BATCH, ACCUM, SEED = 3, 2, 8, 42
ENCODER_LR, HEAD_LR, WEIGHT_DECAY, DROPOUT = 2e-5, 1e-3, 0.01, 0.1
EVAL_BATCH = 4
TFIDF_C_VALUES = (0.1, 0.3, 1, 3, 10)


class Mitigator(torch.nn.Module):
    """Encoder, mean pooling, dropout, then Linear(hidden, 5)."""

    def __init__(self, encoder: torch.nn.Module, dropout: float = DROPOUT):
        super().__init__()
        self.encoder = encoder
        self.dropout = dropout
        self.head = torch.nn.Linear(encoder.config.hidden_size, len(CLASSES))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        fp16 = input_ids.device.type == "cuda"
        with torch.autocast(device_type=input_ids.device.type, dtype=torch.float16 if fp16 else torch.bfloat16,
                            enabled=fp16):
            hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        pooled = mean_pool(hidden, attention_mask)
        return self.head(torch.nn.functional.dropout(pooled, self.dropout, self.training))


def pad_batch(ids: list[np.ndarray], rows: np.ndarray, pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(input_ids, attention_mask) for `rows`, padded to a multiple of eight."""
    width = (max(len(ids[i]) for i in rows) + 7) // 8 * 8
    inputs = torch.full((len(rows), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for k, i in enumerate(rows):
        inputs[k, :len(ids[i])] = torch.as_tensor(np.asarray(ids[i], dtype=np.int64))
        mask[k, :len(ids[i])] = 1
    return inputs, mask


def batches(rows: np.ndarray, length: np.ndarray, rng: np.random.Generator, size: int = BATCH) -> list[np.ndarray]:
    """Every row once, shuffled, with rows of similar length together to limit padding."""
    order = rng.permutation(rows)
    out = []
    for start in range(0, len(order), size * 50):
        block = order[start:start + size * 50]
        block = block[np.argsort(length[block], kind="stable")]
        out += [block[i:i + size] for i in range(0, len(block), size)]
    rng.shuffle(out)
    return out


@torch.no_grad()
def predict(model: Mitigator, ids: list[np.ndarray], rows: np.ndarray, pad_id: int) -> np.ndarray:
    """(len(ids), 5) probabilities. Only `rows` are filled, the rest stay zero."""
    device = next(model.parameters()).device
    length = np.array([len(row) for row in ids])
    model.eval()
    ordered = rows[np.argsort(-length[rows], kind="stable")]
    out = np.zeros((len(ids), len(CLASSES)), dtype=np.float32)
    for start in range(0, len(ordered), EVAL_BATCH):
        chunk = ordered[start:start + EVAL_BATCH]
        inputs, mask = pad_batch(ids, chunk, pad_id)
        out[chunk] = torch.sigmoid(model(inputs.to(device), mask.to(device))).cpu().numpy()
    return out


def macro_average_precision(y: np.ndarray, probability: np.ndarray) -> float:
    return float(np.mean([average_precision_score(y[:, i], probability[:, i]) for i in range(y.shape[1])]))


def fit(
    model: Mitigator,
    ids: list[np.ndarray],
    y: np.ndarray,
    train_rows: np.ndarray,
    val_rows: np.ndarray,
    pad_id: int,
    rng: np.random.Generator,
    epochs: int = EPOCHS,
    batch: int = BATCH,
    accumulate: int = ACCUM,
    log=print,
) -> tuple[dict, int, float]:
    """Train, and return the weights of the epoch with the best val macro AP, that epoch and its score."""
    from transformers import get_linear_schedule_with_warmup

    device = next(model.parameters()).device
    length = np.array([len(row) for row in ids])
    steps = max((len(train_rows) // batch) // accumulate * epochs, 1)
    optimizer = torch.optim.AdamW([{"params": model.encoder.parameters(), "lr": ENCODER_LR},
                                   {"params": model.head.parameters(), "lr": HEAD_LR}], weight_decay=WEIGHT_DECAY)
    schedule = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_state, best_epoch, best_score = None, 0, -1.0
    started = time.time()
    for epoch in range(epochs):
        model.train()
        todo = batches(train_rows, length, rng, batch)
        running = 0.0
        for n, rows in enumerate(todo, 1):
            inputs, mask = pad_batch(ids, rows, pad_id)
            logits = model(inputs.to(device), mask.to(device))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, torch.as_tensor(y[rows], dtype=torch.float32, device=device))
            scaler.scale(loss / accumulate).backward()
            running += loss.item()
            if n % accumulate == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                schedule.step()
            if n % 200 == 0:
                done = n + epoch * len(todo)
                left = (time.time() - started) / done * (epochs * len(todo) - done) / 60
                log(f"epoch {epoch + 1} batch {n}/{len(todo)} loss {running / n:.4f}, about {left:.0f} min left")
        probability = predict(model, ids, val_rows, pad_id)
        score = macro_average_precision(y[val_rows], probability[val_rows])
        log(f"epoch {epoch + 1} val macro AP {score:.4f}")
        if score > best_score:
            best_epoch, best_score = epoch + 1, score
            best_state = {name: {k: v.detach().cpu().clone() for k, v in getattr(model, name).state_dict().items()}
                          for name in ("encoder", "head")}
    return best_state, best_epoch, best_score


def load_cases() -> tuple[pd.DataFrame, dict]:
    """The labelled cases of src.mitigator, with their text and frozen embeddings, and the counts."""
    from src.dataset import load_cases as load_pool

    index, embedding = mitigator.load_embeddings(EMBEDDINGS)
    labels, counts = mitigator.mitigator_labels(conditions._f_cases())
    cases, vectors, counts["dropped_no_embedding"] = mitigator.join(labels, index, embedding)
    text = load_pool(pool=True, columns=["source_url", data.TEXT_COL])
    cases = cases.merge(text, on="source_url", how="left", validate="one_to_one")
    cases["embedding"] = list(vectors)
    counts.update(embeddings=len(index), used=len(cases))
    return cases, counts


def tfidf_probability(text: pd.Series, y: np.ndarray, split: np.ndarray) -> np.ndarray:
    """The word count baseline: one logistic regression per class, C chosen on val."""
    train, val = split == "train", split == "val"
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200_000, sublinear_tf=True)
    vectorizer.fit(text[train])
    matrix = vectorizer.transform(text)
    out = np.zeros(y.shape)
    for column in range(y.shape[1]):
        best = None
        for c in TFIDF_C_VALUES:
            model = LogisticRegression(C=c, max_iter=3000, class_weight="balanced")
            model.fit(matrix[train], y[train, column])
            probability = model.predict_proba(matrix)[:, 1]
            score = average_precision_score(y[val, column], probability[val])
            if best is None or score > best[0]:
                best = (score, probability)
        out[:, column] = best[1]
    return out


def cutoffs_on_val(y: np.ndarray, probability: np.ndarray, split: np.ndarray) -> list[float]:
    val = split == "val"
    return [mitigator.tune_cutoff(probability[val, i], y[val, i].astype(bool)) for i in range(y.shape[1])]


def comparison(y: np.ndarray, split: np.ndarray, models: dict[str, np.ndarray]) -> pd.DataFrame:
    """One row per model and split: macro AP, AUC and F1, then the AUC of each class.

    `always yes` answers every class for every case. It shows what F1 is worth here.
    """
    models = {**models, "always yes": np.ones(y.shape)}
    rows = []
    for name, probability in models.items():
        cutoffs = [0.5] * y.shape[1] if name == "always yes" else cutoffs_on_val(y, probability, split)
        for part in ("val", "test"):
            mask = split == part
            auc = [roc_auc_score(y[mask, i], probability[mask, i]) for i in range(y.shape[1])]
            rows.append({
                "model": name,
                "split": part,
                "average_precision": macro_average_precision(y[mask], probability[mask]),
                "auc": float(np.mean(auc)),
                "f1": float(np.mean([f1_score(y[mask, i], probability[mask, i] > cutoffs[i], zero_division=0)
                                     for i in range(y.shape[1])])),
                **{f"auc {code}": float(value) for code, value in zip(CLASSES, auc)},
            })
    return pd.DataFrame(rows)


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(row) + " |" for row in rows)]


def why_this_head(by_model: dict) -> list[str]:
    """Why the fine-tuned model is the head, and whether word counts beat it on val."""
    fine = by_model["fine-tuned ModernBERT"].loc["val", "average_precision"]
    words = by_model["word counts"].loc["val", "average_precision"]
    lines = ["The fine-tuned model is the head because the plan asks for one that reuses the guideline classifier."]
    if words > fine:
        lines.append(f"It is not the best scorer. Word counts are higher on val average precision, "
                     f"{words:.3f} against {fine:.3f}.")
    return lines


def readme(counts: dict, class_counts: dict, summary: pd.DataFrame, table: pd.DataFrame, epoch: int) -> str:
    def cell(value) -> str:
        return "" if pd.isna(value) else f"{value:.3f}"

    by_model = {name: block.set_index("split") for name, block in summary.groupby("model", sort=False)}
    compared = [[name, cell(block.loc["val", "average_precision"]), cell(block.loc["test", "average_precision"]),
                 cell(block.loc["test", "auc"]), cell(block.loc["test", "f1"])] for name, block in by_model.items()]
    detail = []
    for _, row in table.loc[table["split"].eq("test")].iterrows():
        positives = "" if pd.isna(row["positives"]) else f"{row['positives']:,}"
        detail.append([row["regime"], row["class"], f"{row['cases']:,}", positives,
                       *(cell(row[s]) for s in mitigator.SCORES)])
    return "\n".join([
        "# Mitigator head",
        "",
        "ModernBERT-4096, fine-tuned from the guideline checkpoint on five mitigating conditions.",
        "",
        "    python -m src.mitigator_finetune --train    # train and write these files",
        "    python -m src.mitigator_finetune            # score the saved model again",
        "",
        "The model is `runs/mitigator/mitigator_modernbert.pt`. It is about 600 MB and not in git.",
        f"It holds the weights of epoch {epoch} of {EPOCHS}, the one with the best val average precision.",
        "The pipeline and the app do not use this head.",
        "",
        "## Label source",
        "",
        *mitigator.LABEL_SOURCE,
        "Those sections hold the verdict, so they are labels, never features. The input is `text_features`.",
        "The scores measure agreement with these rule based labels, not with labels checked by hand.",
        "",
        "## Counts",
        "",
        f"- Embeddings loaded: {counts['embeddings']:,}",
        f"- Guideline F cases: {counts['cases']:,}",
        f"- Dropped, no Guideline F citation: {counts['dropped_no_citation']:,}",
        f"- Dropped, no embedding: {counts['dropped_no_embedding']:,}",
        f"- Cases used: {counts['used']:,}. Train {counts['train']:,}, val {counts['val']:,},"
        f" test {counts['test']:,}",
        *(f"- Cases citing `{code}`, a class: {count:,}" for code, count in class_counts.items()),
        *(f"- Cases citing `{code}`, no class: {counts[code]:,}" for code in mitigator.REPORTED_ONLY),
        "",
        "The `20(f)` and `20(g)` counts are over every case with a citation.",
        "",
        "## Compared with two baselines",
        "",
        "Macro averages over the five classes, on the same cases and split. `comparison.csv` has every class.",
        "",
        "- `fine-tuned ModernBERT` is this head.",
        "- `frozen ModernBERT` is a logistic regression per class on fixed embeddings. See `frozen/`.",
        "- `word counts` is a logistic regression per class on TF-IDF of words and word pairs.",
        "- `always yes` predicts every class for every case.",
        "",
        *_table(["Model", "Val AP", "Test AP", "Test AUC", "Test F1"], compared),
        "",
        "One run with one seed.",
        "",
        *why_this_head(by_model),
        "",
        "## Test metrics by regime",
        "",
        "A blank cell means there is nothing to measure. The macro average is over the classes with a value.",
        "`metrics.csv` has these and the val rows. `thresholds.json` has each class's cutoff.",
        "",
        *_table(["Regime", "Class", "Cases", "Positives", "Precision", "Recall", "F1", "AP", "AUC"], detail),
    ]) + "\n"


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _start_model(y_train: np.ndarray) -> Mitigator:
    """The guideline checkpoint's encoder with a new head, biased to each class's rate."""
    guideline_model, _, device = infer._load(str(infer.checkpoint_path()))
    model = Mitigator(guideline_model.encoder).to(device)
    rate = y_train.mean(0)
    with torch.no_grad():
        model.head.bias.copy_(torch.tensor(np.log(rate / (1 - rate)), device=device))
        model.head.weight.mul_(0.1)
    model.encoder.gradient_checkpointing_enable()
    return model


def load_model(path: Path) -> tuple[Mitigator, int]:
    """The saved mitigator model and the epoch it came from."""
    from transformers import AutoConfig, AutoModel

    if not path.is_file():
        raise FileNotFoundError(f"No mitigator model at {path}. Train it with --train.")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = Mitigator(AutoModel.from_config(AutoConfig.from_pretrained(BASE_MODEL), attn_implementation="sdpa"))
    model.encoder.load_state_dict(saved["encoder"])
    model.head.load_state_dict(saved["head"])
    return model.to(_device()).eval(), int(saved["epoch"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", action="store_true", help="train a new model before scoring")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True, encoding="utf-8")

    from transformers import AutoTokenizer

    cases, counts = load_cases()
    y = cases[list(CLASSES)].to_numpy().astype(np.float32)
    split = cases["split"].to_numpy()
    rows = {part: np.flatnonzero(split == part) for part in ("train", "val", "test")}
    counts.update({part: len(chosen) for part, chosen in rows.items()})
    text = cases[data.TEXT_COL].fillna("")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    ids = data.tokenize(tokenizer, text.tolist(), MAX_LENGTH)
    pad_id = tokenizer.pad_token_id or 0

    if args.train:
        torch.manual_seed(SEED)
        model = _start_model(y[rows["train"]])
        state, epoch, _ = fit(model, ids, y, rows["train"], rows["val"], pad_id, np.random.default_rng(SEED))
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({**state, "epoch": epoch}, args.checkpoint)
    model, epoch = load_model(args.checkpoint)

    probability = predict(model, ids, np.concatenate([rows["val"], rows["test"]]), pad_id)
    cutoffs = cutoffs_on_val(y, probability, split)
    table = mitigator.metrics(y, probability, cutoffs, split, cases["guideline_regime"].to_numpy())

    vectors = np.stack(cases["embedding"].to_numpy())
    train, val = split == "train", split == "val"
    frozen = mitigator.fit(vectors[train], y[train], vectors[val], y[val])
    summary = comparison(y, split, {
        "fine-tuned ModernBERT": probability,
        "frozen ModernBERT": np.column_stack([entry["model"].predict_proba(vectors)[:, 1] for entry in frozen]),
        "word counts": tfidf_probability(text, y, split),
    })

    thresholds = {}
    for column, code in enumerate(CLASSES):
        truth = y[val, column].astype(bool)
        thresholds[code] = {
            "cutoff": cutoffs[column],
            "val_average_precision": float(average_precision_score(truth, probability[val, column])),
            "val_f1": float(f1_score(truth, probability[val, column] > cutoffs[column], zero_division=0)),
        }
    class_counts = {code: int(cases[code].sum()) for code in CLASSES}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_DIR / "metrics.csv", index=False)
    summary.to_csv(OUT_DIR / "comparison.csv", index=False)
    (OUT_DIR / "thresholds.json").write_text(
        json.dumps(thresholds, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "README.md").write_text(readme(counts, class_counts, summary, table, epoch), encoding="utf-8")
    print(summary[["model", "split", "average_precision", "auc", "f1"]].to_string(index=False))
    print(f"Wrote metrics.csv, comparison.csv, thresholds.json and README.md to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
