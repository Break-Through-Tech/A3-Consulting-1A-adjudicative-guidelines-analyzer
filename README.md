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

Both pages are Streamlit. Neither needs an API key or a GPU. Install the pins in
[requirements.txt](requirements.txt), then run the command from the repo root.

```bash
streamlit run app/dashboard.py
streamlit run app/analyzer.py
```

The dashboard, [app/dashboard.py](app/dashboard.py), reads the cleaned pool through
[src/dashboard_data.py](src/dashboard_data.py). The sidebar filters label tier, citation regime and
decision year. The page then shows outcome counts, the share of FOR and AGAINST rulings, how much of
each guideline sits in each label tier, and the before-and-after of cleaning. A decision year comes from
the decision date. A missing date is left out of the year range rather than filled from the docket number.

The analyzer, [app/analyzer.py](app/analyzer.py), reads the ten cached documents in `results/demo/`. The
sidebar picks a case by case number and date and shows the case header, the guidelines at issue, the
calibrated confidence, the recommendation, the cited conditions with the source around each quote, similar
precedents, and the rationale. A toggle shows all 13 guidelines. Precedent scores are rank-fusion scores:
a rank and a number such as 0.033, not a percentage. The similarity notes and the rationale are marked as
written by the language model named in `provenance.llm_model`. That model gives no prediction and no
confidence. Those come from the heads.

The same page accepts a decision PDF or pasted text and runs it through [src/pipeline.py](src/pipeline.py).
A cached pool case returns at once. New text uses the ModernBERT heads when
`runs/modernbert-4096/best_model.pt` is present, and the TF-IDF heads otherwise. The page shows
`provenance.heads_model`. New text gets no language-model quotes, notes or rationale. Precedent search for
a new decision needs `BAAI/bge-small-en-v1.5` in the Hugging Face cache, so run the app online once. After
that it runs offline. Set `HF_HUB_OFFLINE=1` and leave out the `.env` file.

## Extractor

[src/conditions.py](src/conditions.py) finds the Guideline F conditions a judge cites and records the
character offsets of each citation. It reads the analysis and conclusions, so the hits are labels, not
features for the heads. It does not read the POLICIES section.

Three citation forms are covered:

* SEAD-4, such as `AG ¶ 19(a)`, `¶ 20(b)`, and a list or range under one paragraph.
* Directive 5220.6, such as `E2.A6.1.2.1` and `E2.A6.1.3.1`. A heading with no final number is not a condition.
* Short forms that do not name the paragraph, such as `DC 1` and `MC 3`, plus forms that still do, such as `MC 20(a)`. The short numbered forms are tied to Guideline F by where they sit, and by the case's regime and date.

Coverage of the 13,119 Guideline F cases is in [PROJECT_PLAN.md](PROJECT_PLAN.md) §4. With the SEAD-4 and
Directive patterns, the extractor reads 9,415 of 11,251 SEAD-4 cases (83.7%) and 735 of 937 Directive
cases (78.4%). Those same patterns read 62 of 931 unknown-regime cases (6.7%). The short forms raise the
unknown-regime coverage to 669 of 931 (72%). The remaining 262 unknown-regime cases (28%) cite a condition
in a form this extractor does not read. That is a stated limitation.

The hand check is in [Challenge_Data/CONDITIONS_CHECK.md](Challenge_Data/CONDITIONS_CHECK.md). On the 20
decisions in the cases file, precision is 1.00 overall and by regime: 74 codes found, 0 wrong. Recall is
0.925 overall. It is 1.00 for SEAD-4 and Directive and 0.50 for the unknown-regime rows, because one
decision cites `DC (a)` and `MC (a)` through `MC (d)` with no paragraph number. Of the 30 numbered-form
hits, 29 are correct (0.967). All 30 numbered-form hits drawn only from unknown-regime cases are correct.
The numbered-form claim holds. The cases file does not show that every unknown-regime citation is found.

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
