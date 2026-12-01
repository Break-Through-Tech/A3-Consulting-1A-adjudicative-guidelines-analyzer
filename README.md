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

<!-- Sam writes this section in S5.1. -->

The project compares a TF-IDF baseline, Legal-BERT and ModernBERT guideline heads. See the
[model card](MODEL_CARD.md).

## Evaluation

<!-- Sam writes this section in S5.1. -->

See [EVALUATION.md](EVALUATION.md). The label check has not finished, so the accuracy of the labels is not
measured yet.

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

<!-- Brian writes this section in B4.1. -->

The Streamlit pages are in `app/`. Run the dashboard with `streamlit run app/dashboard.py`.

## Extractor

<!-- Brian writes this section in B4.1. -->

[src/conditions.py](src/conditions.py) finds the conditions a judge cites, with character offsets. It reads
post-verdict sections, so it gives labels, never features.

## CI and tests

<!-- Aryan writes this section in A4.1. -->

[![CI](https://github.com/Break-Through-Tech/A3-Consulting-1C-adjudicative-guidelines-analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/Break-Through-Tech/A3-Consulting-1C-adjudicative-guidelines-analyzer/actions/workflows/ci.yml)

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
