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

The data is public Defense Office of Hearings and Appeals decisions. Teneika Askew's
[doha](https://github.com/TeneikaAskew/doha) project collected them and extracted the PDF text. Our cleaned
copy is in `Challenge_Data/`, and the [data card](Challenge_Data/DATA_CARD.md) describes every column.

| Set | Decisions |
|---|---|
| All cleaned decisions | 30,517 |
| Trainable pool | 21,959 |
| Train | 15,685 |
| Validation | 3,137 |
| Test | 3,137 |

The trainable pool keeps decisions marked for training that have labels from a formal ruling and non-empty
`text_features`. The split is frozen in [splits.parquet](Challenge_Data/splits.parquet). Decisions that share a
case number stay on the same side of it. [src/build_splits.py](src/build_splits.py) shows how it was made.

`text_features` is the only model input. It holds the text before the judge's analysis, such as the findings of
fact. `full_text` states the verdict, so a model that reads it scores high for the wrong reason.

Load the data through [src/dataset.py](src/dataset.py), not from the parquet files.

```python
from src.dataset import load_cases

pool = load_cases()                                      # the trainable pool, with its split
corpus = load_cases(pool=False, columns=["outcome"])     # every decision
```

`load_cases` leaves out `full_text` unless you ask for it. Missing text is an empty string, not null. For
anything about time, use `date`. `case_year` comes from the docket number and is not the decision year.

A hand check of 79 stored guideline labels on 50 cases found 76 correct, or 96.2%, with a 95% interval of
89.4% to 98.7%. See [label_check.md](results/label_check.md).

## Pipeline

<!-- Rashed writes this section in R4.2. -->

[src/pipeline.py](src/pipeline.py) turns one decision into one SEAD-4 JSON document, in the format
[src/schema.py](src/schema.py) defines. It takes a PDF or the decision's text.

```bash
python -m src.pipeline --fit-fallback
python -m src.pipeline decision.pdf --out doc.json
```

The first command trains the fallback heads once, in about 2 minutes. From Python, call
`analyze("decision.pdf")`.

The pipeline runs these steps:

1. Read the PDF with PyMuPDF, the same way the dataset's text was built.
2. Cut the decision into sections and build `text_features`.
3. Predict all 13 guidelines with the [heads](#heads).
4. Find the cited conditions with the [extractor](#extractor).
5. Add the checked LLM quotes, when the case has them cached.
6. Find 5 similar train cases from the findings of fact. See [retrieval](#retrieval).
7. Check the document against the schema. Every quote must equal `full_text` at its offsets.

The recommendation is DENIED when any guideline is AGAINST, and GRANTED otherwise.

Which heads run depends on the input. `provenance.heads_model` in the document names them.

| Input | Heads |
|---|---|
| A validation or test case, passed with its `source_url` | published ModernBERT-4096 outputs |
| Other text, with the checkpoint in `runs/modernbert-4096/` | live ModernBERT-4096 |
| Other text, without the checkpoint | TF-IDF fallback |

The 10 demo cases are finished documents in `results/demo/`, so they need no GPU and no API key. The pipeline
returns one when the `source_url` or the exact text matches. It never calls the LLM. Rationales and similarity
notes exist only for the demo cases.

The first search for similar cases downloads the `BAAI/bge-small-en-v1.5` embedding model. After that the
pipeline works offline.

Text with no decision headings is read whole as the facts, and the document carries a warning. Empty text, or
a decision with headings but no statement of the case or findings of fact, raises `NoFeaturesError` instead of returning a recommendation.

## Heads

<!-- Rashed writes this section in R4.2. -->

One ModernBERT-base encoder reads up to 4,096 tokens of `text_features`. It feeds 13 heads, one per guideline
A to M. Each head gives a probability for not at issue, FOR and AGAINST.

Turning the probabilities into a status takes three settings, all chosen on validation data:

- A temperature per head calibrates the probabilities.
- A guideline is at issue when `p_for + p_against` reaches its threshold in
  [calibration.json](results/heads/modernbert-4096/calibration.json).
- An at-issue guideline is AGAINST when `p_against / (p_for + p_against)` is above its cutoff in
  [direction_thresholds.json](results/heads/modernbert-4096/direction_thresholds.json), and FOR otherwise.

Guidelines B C D E F G H J have enough cases to report with confidence. Treat A I K L M with care. Guideline A
has only 3 directional findings in the pool, and its threshold means it never predicts at issue.

The validation and test probabilities are committed in `results/heads/modernbert-4096/`. Join them to the data
on `source_url`, because several decisions share a case number. The 600 MB checkpoint is not in git.

The TF-IDF fallback is a logistic regression per guideline. It uses no temperature and a direction cutoff of
0.5.

These commands check the published probabilities and rebuild the metric report. Neither needs a GPU.

```bash
python -m src.heads.publish --check-only --out-dir results/heads/modernbert-4096
python -m src.heads.report
```

[src/heads/README.md](src/heads/README.md) has the training commands. The metrics are in the
[model card](MODEL_CARD.md) and [EVALUATION.md](EVALUATION.md).

A separate [mitigator head](results/mitigator/README.md) predicts which of the Guideline F conditions
AG ¶ 20(a) to 20(e) a decision names. The pipeline and the app do not use it.

## LLM layer

<!-- Rashed writes this section in R4.2. -->

Claude Haiku 5.5 does three jobs through [src/llm/](src/llm/), all on the Message Batches API. It gives no
prediction and no confidence. Every probability comes from the heads.

| Job | What the model gets | What is kept |
|---|---|---|
| Extract Guideline F conditions | the analysis and conclusions, with citations hidden | quotes found in `full_text` |
| Write a similarity note | the case's findings of fact and one precedent paragraph | notes that state no score |
| Write a rationale | the predicted statuses, recommendation and conditions | rationales that pass every check |

The model never supplies offsets. [src/llm/verify.py](src/llm/verify.py) finds each quote in the decision and
drops the ones it can't find. A rationale is dropped if it quotes text outside its condition's sentence, adds a
number, states a probability, or speaks for a guideline with no condition. On the 10 demo cases, 8 rationales
and 49 of 50 notes passed.

The extraction input includes the analysis, which holds the verdict. Its quotes are evidence and labels, never
model features.

Against the rule extractor as truth, F1 was 83.3% on the 50-case pilot with citations hidden. With recited
guideline wording hidden too, it was 80.0% on the pilot and 80.8% on 100 test cases. In the hand
[traceability check](results/traceability.md), 44 of 50 LLM spans supported their condition. See
[REPORT.md](results/llm/REPORT.md) for the full results.

The app and pipeline read cached results, so they need no API key. To run the LLM stages again, set
`ANTHROPIC_API_KEY` in the environment or in `.env`. The `predict` stages count tokens before any paid call.

```bash
python -m src.llm.pilot run-predict
python -m src.llm.notes predict
```

The code stops at a $1.00 spending cap. The project has spent $0.21, as recorded in
`results/llm/spend.jsonl`. Running a stage again rewrites the committed files in `results/llm/`.

## Models

The guideline heads use the same frozen test split and labels. Macro F1 gives equal weight to the not-at-issue,
FOR and AGAINST classes:

| Guideline model | SEAD-4 macro F1 | Directive macro F1 | Unknown macro F1 |
|---|---:|---:|---:|
| TF-IDF baseline | 0.814 | 0.752 | 0.786 |
| Legal-BERT 512 | 0.726 | 0.727 | 0.722 |
| ModernBERT 2,048 | 0.828 | 0.790 | 0.824 |
| ModernBERT 4,096 | 0.839 | 0.801 | 0.848 |

ModernBERT 4,096 has the highest macro F1 of these four models in each regime. Its full class-level metrics,
calibration and caveats are in [EVALUATION.md](EVALUATION.md) and the [model card](MODEL_CARD.md).

The outcome comparison composes guideline predictions into an outcome (DENIED if any guideline is AGAINST)
and compares that with a separately trained direct TF-IDF outcome model:

| Overall test outcome model | Accuracy | Macro F1 |
|---|---:|---:|
| TF-IDF composed | 0.821 | 0.811 |
| ModernBERT 4,096 composed, default cutoffs | 0.835 | 0.824 |
| ModernBERT 4,096 composed, tuned cutoffs | 0.831 | 0.820 |
| TF-IDF direct | 0.824 | 0.817 |

The separate fine-tuned ModernBERT-4,096 mitigator head predicts cited Guideline F conditions; it is not used
by the pipeline. Its test macro average precision, AUC and F1 are 0.936, 0.872 and 0.890. The word-count
baseline is slightly higher on test average precision (0.943) and F1 (0.891). These scores measure agreement
with parser-extracted condition citations, not whether a condition mitigated a concern. See
[results/mitigator/README.md](results/mitigator/README.md).

## Evaluation

The manual label check found 76 of 79 stored labels correct: **96.2% accuracy**, with a 95% Wilson interval
of 89.4% to 98.7%. This is a pooled audit, not a per-guideline accuracy estimate. Read the complete
[evaluation](EVALUATION.md) and [model card](MODEL_CARD.md) for metrics, methods and limitations.

Headline results:

| Measure | Result |
|---|---|
| ModernBERT 4,096 guideline accuracy / macro F1, SEAD-4 | 0.970 / 0.839 |
| ModernBERT 4,096 guideline accuracy / macro F1, Directive | 0.967 / 0.801 |
| ModernBERT 4,096 guideline accuracy / macro F1, unknown | 0.978 / 0.848 |
| Composed ModernBERT 4,096 outcome accuracy / macro F1, default | 0.835 / 0.824 |
| Fine-tuned mitigator macro AP / AUC / F1 | 0.936 / 0.872 / 0.890 |
| Human-labelled retrieval P@5 / MRR | 0.480 / 0.601 |
| Extractor hand-check precision / recall | 1.000 / 0.925 |
| Traceability supported findings | 78 / 100 (78.0%) |
| Final span resolution | 1,339 / 1,339 (100%) |
| Frozen-split leakage baseline accuracy | 0.824 |

The retrieval rule baseline scored P@5 0.356 and MRR 0.457. The mitigator word-count baseline scored macro
average precision 0.943 and F1 0.891. The label-check accuracy above applies to the stored labels overall;
it is not a correction factor for any model score.

## Retrieval

<!-- Aryan writes this section in A4.1. -->

Precedent search combines two searches over 24,238 decisions:

- Dense search embeds each findings of fact paragraph with `BAAI/bge-small-en-v1.5`, averages them per case,
  and searches with FAISS. See [src/retrieval.py](src/retrieval.py).
- BM25 keyword search matches words, citations and case numbers. See [src/bm25.py](src/bm25.py).

Reciprocal rank fusion joins the two rankings with `k = 60`. The result is a rank-fusion score, not a measure of
similarity. The pipeline searches train cases only.

```bash
python -m src.retrieval --query "unpaid debts" --top-k 5
```

Add `--mode dense` or `--mode bm25` to run one search alone.

We fixed the relevance rule before labelling. A precedent is relevant when it is not the query case, shares at
least one guideline with the query, and has the same FOR or AGAINST ruling on a shared guideline.

The [50 queries](Challenge_Data/retrieval_queries_50.json) are test cases covering guidelines B to M, with 26
AGAINST and 24 FOR. By regime they are 39 SEAD-4, 5 Directive and 6 unknown. The team labelled the top 5 hybrid
hits of every query by hand.

| Mode | Scored by | P@5 | MRR |
|---|---|---|---|
| hybrid | hand labels | 0.480 | 0.601 |
| hybrid | automatic rule | 0.356 | 0.457 |
| dense | automatic rule | 0.316 | 0.394 |
| BM25 | automatic rule | 0.376 | 0.526 |

Under the automatic rule, BM25 alone scores higher than hybrid. Dense and BM25 hits were not labelled by hand.
The rule and the hand labels agree on 215 of 250 hits. The dataset has no ruling for 4 query cases, so the rule
scores all their hits as irrelevant. See [retrieval_eval.md](results/retrieval_eval.md).

```bash
python -m src.query_set --score-labels Challenge_Data/retrieval_relevance_labels.csv
```

To rebuild the dense index, run the command below. A GPU makes it much faster. To rebuild the keyword index,
delete `Challenge_Data/precedents_bm25.pkl.gz`, and the next search builds it again.

```bash
python -m src.retrieval --build
```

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

[![CI](https://github.com/Break-Through-Tech/A3-Consulting-1A-adjudicative-guidelines-analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/Break-Through-Tech/A3-Consulting-1A-adjudicative-guidelines-analyzer/actions/workflows/ci.yml)

The [CI workflow](.github/workflows/ci.yml) runs on every pull request to `main` and every push to it. It uses
Python 3.14 on CPU and runs these steps:

1. Pre-commit checks for trailing whitespace, file endings, YAML syntax and files over 50 MB.
2. `src.validate`, which checks the cleaned data, the splits and the extracted conditions.
3. Training the TF-IDF fallback heads, which the pipeline tests need.
4. The tests in `tests/`, with `pytest`.

The pre-commit checks skip `Challenge_Data/` and `results/`, so committed data stays byte for byte the same.

Run the tests locally with these commands.

```bash
python -m src.pipeline --fit-fallback
pytest
```

Each test file also runs alone, such as `python tests/test_schema.py`. The pipeline tests read the embedding
model from the local cache. On a new machine, run one search first to download it. Tests of live ModernBERT are
skipped without the checkpoint.

Run the pre-commit checks with this command.

```bash
pre-commit run --all-files
```

`python -m src.validate` rewrites `Challenge_Data/README.md` and `Challenge_Data/validation.json`. Don't commit
those changes unless the data changed.

## Repository layout

<!-- Sam writes this section. -->

`src/` holds the library code, `app/` the Streamlit pages, `notebooks/` the numbered scripts and `tests/` the
tests. `Challenge_Data/` holds the dataset and `results/` the committed outputs.

## Team

<!-- Sam writes this section. -->

Rashed Alsaidi, Aryan Sigdel, Brian Martinez Flores and Samriddhi Srivastava.
