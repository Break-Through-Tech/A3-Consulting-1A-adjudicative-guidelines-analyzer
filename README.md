# SEAD-4 adjudication analyzer

## What this is

<!-- Sam writes this section. -->

This project reads DOHA security clearance decisions and estimates which SEAD-4 guidelines are at issue and
which way each goes. It is a Break Through Tech AI Studio project for A3 Consulting, and it doesn't decide a
clearance.

## Quickstart

<!-- Sam writes this section. -->

Use Python 3.14 and run these from the repo root. The last command needs the analyzer app, which is not
merged yet.

```bash
python -m pip install -r requirements.txt
python -m src.pipeline --fit-fallback
streamlit run app/analyzer.py
```

## Data

<!-- Aryan writes this section in A4.1. -->

The cleaned decisions are in `Challenge_Data/` and load through [src/dataset.py](src/dataset.py). See the
[data card](Challenge_Data/DATA_CARD.md).

## Pipeline

<!-- Rashed writes this section in R4.2. -->

[src/pipeline.py](src/pipeline.py) turns one decision into one SEAD-4 JSON document, in the format
[src/schema.py](src/schema.py) defines.

## Heads

<!-- Rashed writes this section in R4.2. -->

13 three-way heads, one per guideline A to M, predict not at issue, FOR or AGAINST. See
[src/heads/README.md](src/heads/README.md).

## LLM layer

<!-- Rashed writes this section in R4.2. -->

Claude Haiku 5.5 extracts quotes and writes similarity notes and rationales through [src/llm/](src/llm/). It
gives no prediction and no confidence.

## Models

<!-- Sam writes this section in S5.1. -->

The project compares a TF-IDF baseline, Legal-BERT and ModernBERT guideline heads. See the
[model card](MODEL_CARD.md).

## Evaluation

<!-- Sam writes this section in S5.1. -->

See [EVALUATION.md](EVALUATION.md). The label check has not finished, so the accuracy of the labels is not
measured yet.

## Retrieval

<!-- Aryan writes this section in A4.1. -->

Precedent search combines BM25 and dense search in [src/retrieval.py](src/retrieval.py) and
[src/bm25.py](src/bm25.py).

## App and dashboard

<!-- Brian writes this section in B4.1. -->

The Streamlit pages are in `app/`. Run the dashboard with `streamlit run app/dashboard.py`.

## Extractor

<!-- Brian writes this section in B4.1. -->

[src/conditions.py](src/conditions.py) finds the conditions a judge cites, with character offsets. It reads
post-verdict sections, so it gives labels, never features.

## CI and tests

<!-- Aryan writes this section in A4.1. -->

Run the tests with `pytest` after fitting the fallback heads. The
[CI workflow](.github/workflows/ci.yml) runs pre-commit, `src.validate` and the tests.

## Repository layout

<!-- Sam writes this section. -->

`src/` holds the library code, `app/` the Streamlit pages, `notebooks/` the numbered scripts and `tests/` the
tests. `Challenge_Data/` holds the dataset and `results/` the committed outputs.

## Team

<!-- Sam writes this section. -->

Rashed Alsaidi, Aryan Sigdel, Brian Martinez Flores and Samriddhi Srivastava.
