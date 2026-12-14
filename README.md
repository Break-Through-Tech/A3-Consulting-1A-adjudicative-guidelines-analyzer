# SEAD-4 adjudication analyzer for A3 Consulting

This project predicts and explains the outcome of security clearance hearings. Our team built it in the Break
Through Tech AI Studio, Fall 2026, with the host company A3 Consulting LLC.

## Highlights

- The pipeline turns one DOHA decision, as a PDF or as text, into a SEAD-4 JSON document. The document holds
  the status of all 13 guidelines, a GRANTED or DENIED recommendation, the cited conditions with exact source
  offsets, and 5 similar precedents.
- ModernBERT, fine-tuned to read 4,096 tokens, reached a macro F1 of 0.839 on SEAD-4 test cases. The TF-IDF
  baseline scored 0.814, and Legal-BERT at 512 tokens scored 0.726.
- Hybrid precedent search, which joins BM25 and dense search, scored a precision at 5 of 0.480 and a mean
  reciprocal rank of 0.601 on 250 hand-labelled hits.
- The pipeline checks every quote from the language model against the decision text. All 1,339 final quotes
  resolve to their place in the text.
- Two Streamlit pages, a data dashboard and a case analyzer, run with no GPU and no API key.

## Project overview

**Objective.** The tool reads public DOHA security clearance decisions. For each decision it estimates which
SEAD-4 guidelines, A to M, are at issue, which way each one goes, and the likely outcome. It gives evidence that
a reviewer can check.

**Scope.** The project covers hearing decisions from 1996 to 2026. Appeals are not a prediction target, because
only 7 of 4,763 appeals carry the labels this approach needs. The tool supports a human reviewer. It does not
decide a clearance.

**Goals.** The challenge set four goals. The tool predicts the outcome, classifies the guidelines at issue,
extracts the disqualifying and mitigating conditions with traceable evidence, and retrieves similar precedents.
The demo accepts a case and returns all four results.

**Motivation and business relevance.** A3 Consulting builds tools that help reviewers and adjudicators use
public precedent in security clearance work. Adjudicators, lawyers and applicants read long decisions to find
how judges ruled on similar facts. This tool flags the guidelines at issue, points to the exact sentences behind
each finding, and lists comparable cases. A reviewer can check every claim against the source text instead of
trusting a score.

## Quickstart

Use Python 3.14. You need no GPU and no API key.

1. Clone the repository and enter it.

   ```bash
   git clone https://github.com/Break-Through-Tech/A3-Consulting-1A-adjudicative-guidelines-analyzer.git
   cd A3-Consulting-1A-adjudicative-guidelines-analyzer
   ```

2. Create and activate a virtual environment.

   ```bash
   python -m venv .venv
   source .venv/bin/activate      # Windows: .venv\Scripts\activate
   ```

3. Install the pinned packages.

   ```bash
   python -m pip install -r requirements.txt
   ```

4. Train the TF-IDF fallback heads once. This step takes about 2 minutes.

   ```bash
   python -m src.pipeline --fit-fallback
   ```

5. Start the analyzer app or the dashboard.

   ```bash
   streamlit run app/analyzer.py
   streamlit run app/dashboard.py
   ```

6. Run the tests with `pytest` if you want to check the install.

## Data

The cleaned dataset has 30,517 deduplicated DOHA security clearance decisions from 1996 to 2026, with 66
columns, in `Challenge_Data/cases_clean_*.parquet`. [Challenge_Data/DATA_CARD.md](Challenge_Data/DATA_CARD.md)
and [Challenge_Data/README.md](Challenge_Data/README.md) list the full schema and the cleaning repairs. They
also describe the label quality tiers in `label_source`: `formal_ruling`, `inherited_from_hearing`,
`regex_fallback` and `none`.

- **Trainable pool.** The pool has 21,959 decisions. Each one has `use_for_training=True`,
  `label_source="formal_ruling"` and non-empty `text_features`. The `text_features` column holds only the
  sections before the verdict.
- **Frozen split.** `Challenge_Data/splits.parquet` splits the pool 71.4%, 14.3% and 14.3% into `train` with
  15,685 rows, `val` with 3,137 rows and `test` with 3,137 rows. The split is stratified and grouped by
  `split_group`, which is the `case_number`, so no case appears in two splits.
- **Loading data.** Always load the data through [src/dataset.py](src/dataset.py).

  ```python
  from src.dataset import load_cases

  pool = load_cases()                 # 21,959-row trainable pool with `split` attached (omits heavy `full_text`)
  all_rows = load_cases(pool=False)   # all 30,517 cleaned rows for EDA / corpus tasks
  ```

**Preprocessing and assumptions.**

- The team deduplicated the decisions to 30,517 rows. The [data card](Challenge_Data/DATA_CARD.md) lists the
  cleaning repairs.
- The model input is `text_features`. The pipeline builds it only from the sections before the verdict, so the
  judge's ruling does not leak into the features. Training leaves out rows whose `text_features` is empty.
- Training uses only `formal_ruling` labels. The `regex_fallback` tier has about 60% precision, so the team
  keeps it for review and not for training.
- The split groups rows by case number, so no case appears in two splits.
- The year of a decision comes from its decision date, never from the docket number.

## Exploratory data analysis

The full write-up is in [notebooks/EDA_REPORT.md](notebooks/EDA_REPORT.md).
[notebooks/03_exploratory_data_analysis.py](notebooks/03_exploratory_data_analysis.py) builds it.

![Outcome distribution](notebooks/outcome_distribution.png)

*Figure 1. Outcomes across all 30,517 decisions. DENIED, at 62.8%, outnumbers GRANTED, at 32.8%, about 2 to 1.
REMANDED and REVOKED are rare. This imbalance is why the split is stratified and why we report macro F1 next to
accuracy.*

![Guideline analysis](notebooks/guideline_analysis.png)

*Figure 2. Guidelines in formal rulings. Financial Considerations, Guideline F, appears in 59.7% of cases.
Personal Conduct, Guideline E, appears in 30.5%. Allegiance, Guideline A, has 4 cases. A case has 1.49
guidelines on average, so the task is a multi-label problem with a long tail. We report the heads for the rare
guidelines A, I, K, L and M with caveats. The pie chart shows that 72.4% of labels are formal rulings, the tier
we train on.*

![Text length analysis](notebooks/text_length_analysis.png)

*Figure 3. Length of `text_features`. The median is 6,652 characters and the 99th percentile is 25,089. 98% of
documents run past 512 tokens. This finding led us to a long-context encoder, ModernBERT at 4,096 tokens,
instead of a 512-token model.*

## Why these methods

- **ModernBERT at 4,096 tokens.** A 512-token encoder cuts off 97% of texts. A 4,096-token encoder cuts off 5%.
  We trained it on free Kaggle T4 GPUs. We trained Legal-BERT at 512 tokens as the comparison, and it scored
  lower.
- **One head per guideline.** Each head picks FOR, AGAINST or not at issue, because judges rule on each
  guideline separately. The recommendation is DENIED when any guideline is AGAINST. A reviewer can see which
  guideline sets the recommendation.
- **Calibration and cutoffs chosen on validation data.** Reviewers need a confidence they can read, so each
  head gets its own temperature and thresholds.
- **TF-IDF and logistic regression as the baseline and fallback.** This model is fast, transparent and needs no
  GPU, so the app works on any machine.
- **A rule-based extractor and a checked language model.** Judges cite conditions in fixed forms, and rules read
  those forms with a precision of 1.00. The language model reads the rest. The pipeline keeps only the quotes
  it finds in the decision, so every quote a reviewer sees has a source.
- **Hybrid BM25 and dense retrieval.** BM25 matches docket numbers and `AG ¶` citations exactly. Dense
  embeddings find similar facts that use different words. Reciprocal Rank Fusion joins the two lists without
  tuned weights.
- **Streamlit.** Streamlit turns the pipeline into a demo the host company can open without front-end work.

## Pipeline

[src/pipeline.py](src/pipeline.py) turns one decision into one SEAD-4 JSON document, in the format that
[src/schema.py](src/schema.py) defines. It takes a PDF or the text of a decision.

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
5. Add the checked language model quotes, when the case has them cached.
6. Find 5 similar train cases from the findings of fact. See [retrieval](#retrieval).
7. Check the document against the schema. Every quote must equal `full_text` at its offsets.

The recommendation is DENIED when any guideline is AGAINST, and GRANTED otherwise.

The input decides which heads run. `provenance.heads_model` in the document names them.

| Input | Heads |
|---|---|
| A validation or test case, passed with its `source_url` | Published ModernBERT-4096 outputs |
| Other text, with the checkpoint in `runs/modernbert-4096/` | Live ModernBERT-4096 |
| Other text, without the checkpoint | TF-IDF fallback |

The 10 demo cases are finished documents in `results/demo/`, so they need no GPU and no API key. The pipeline
returns a demo document when the `source_url` or the exact text matches. The pipeline never calls the language
model. Only the demo cases have rationales and similarity notes.

The first search for similar cases downloads the `BAAI/bge-small-en-v1.5` embedding model. After that the
pipeline works offline.

The pipeline reads text with no decision headings as one block of facts, and the document carries a warning.
Empty text raises `NoFeaturesError` instead of returning a recommendation. So does a decision with headings but
no statement of the case or findings of fact.

## Heads

One ModernBERT-base encoder reads up to 4,096 tokens of `text_features`. It feeds 13 heads, one for each
guideline from A to M. Each head gives a probability for not at issue, FOR and AGAINST.

Three settings turn the probabilities into a status. We chose all three on validation data.

- A temperature for each head calibrates the probabilities.
- A guideline is at issue when `p_for + p_against` reaches its threshold in
  [calibration.json](results/heads/modernbert-4096/calibration.json).
- An at-issue guideline is AGAINST when `p_against / (p_for + p_against)` is above its cutoff in
  [direction_thresholds.json](results/heads/modernbert-4096/direction_thresholds.json). Otherwise it is FOR.

Guidelines B, C, D, E, F, G, H and J have enough cases to report with confidence. Read the results for A, I, K,
L and M with care. Guideline A has only 3 directional findings in the pool, and its threshold means it never
predicts at issue.

The validation and test probabilities are in `results/heads/modernbert-4096/`. Join them to the data on
`source_url`, because several decisions share a case number. The 600 MB checkpoint is not in git.

The TF-IDF fallback is one logistic regression for each guideline. It uses no temperature, and its direction
cutoff is 0.5.

These commands check the published probabilities and rebuild the metric report. Neither needs a GPU.

```bash
python -m src.heads.publish --check-only --out-dir results/heads/modernbert-4096
python -m src.heads.report
```

[src/heads/README.md](src/heads/README.md) has the training commands. The metrics are in the
[model card](MODEL_CARD.md) and [EVALUATION.md](EVALUATION.md).

A separate [mitigator head](results/mitigator/README.md) predicts which Guideline F conditions, AG ¶ 20(a) to
20(e), a decision names. The pipeline and the app do not use it.

## Language model layer

Claude Haiku 5.5 does three jobs through [src/llm/](src/llm/), all on the Message Batches API. It gives no
prediction and no confidence. Every probability comes from the heads.

| Job | What the model gets | What the pipeline keeps |
|---|---|---|
| Extract Guideline F conditions | The analysis and conclusions, with citations hidden | Quotes found in `full_text` |
| Write a similarity note | The case's findings of fact and one precedent paragraph | Notes that state no score |
| Write a rationale | The predicted statuses, recommendation and conditions | Rationales that pass every check |

The model never supplies offsets. [src/llm/verify.py](src/llm/verify.py) finds each quote in the decision and
drops the quotes it can't find. It drops a rationale that quotes text outside its condition's sentence, adds a
number, states a probability, or speaks for a guideline with no condition. On the 10 demo cases, 8 rationales
and 49 of 50 notes passed.

The extraction input includes the analysis, which holds the verdict. Its quotes serve as evidence and labels,
never as model features.

We scored extraction against the rule extractor. With citations hidden, F1 was 83.3% on the 50-case pilot.
With the recited guideline wording hidden too, F1 was 80.0% on the pilot and 80.8% on 100 test cases. In the
hand [traceability check](results/traceability.md), 44 of 50 spans from the language model supported their
condition. [REPORT.md](results/llm/REPORT.md) has the full results.

The app and the pipeline read cached results, so they need no API key. To run the language model stages again,
set `ANTHROPIC_API_KEY` in the environment or in `.env`. The `predict` stages count tokens before any paid call.

```bash
python -m src.llm.pilot run-predict
python -m src.llm.notes predict
```

The code stops at a spending cap of $1.00. The project has spent $0.21, as `results/llm/spend.jsonl` records.
Running a stage again rewrites the committed files in `results/llm/`.

## Models

The guideline heads use the same frozen test split and labels. Macro F1 gives equal weight to the not at issue,
FOR and AGAINST classes.

| Guideline model | SEAD-4 macro F1 | Directive macro F1 | Unknown macro F1 |
|---|---:|---:|---:|
| TF-IDF baseline | 0.814 | 0.752 | 0.786 |
| Legal-BERT 512 | 0.726 | 0.727 | 0.722 |
| ModernBERT 2,048 | 0.828 | 0.790 | 0.824 |
| ModernBERT 4,096 | 0.839 | 0.801 | 0.848 |

ModernBERT 4,096 has the highest macro F1 of these four models in each regime. [EVALUATION.md](EVALUATION.md)
and the [model card](MODEL_CARD.md) have its full metrics for each class, its calibration and its caveats.

The outcome comparison combines the guideline predictions into an outcome. The outcome is DENIED if any
guideline is AGAINST. We compare that outcome with a direct TF-IDF outcome model trained on its own.

| Overall test outcome model | Accuracy | Macro F1 |
|---|---:|---:|
| TF-IDF composed | 0.821 | 0.811 |
| ModernBERT 4,096 composed, default cutoffs | 0.835 | 0.824 |
| ModernBERT 4,096 composed, tuned cutoffs | 0.831 | 0.820 |
| TF-IDF direct | 0.824 | 0.817 |

The mitigator head is a separate fine-tuned ModernBERT-4,096 model that predicts cited Guideline F conditions.
The pipeline does not use it. On test, its macro average precision is 0.936, its AUC is 0.872 and its F1 is
0.890. The word-count baseline scores higher on test average precision, 0.943, and on F1, 0.891. These scores
measure agreement with the condition citations a parser extracted. They do not measure whether a condition
mitigated a concern. See [results/mitigator/README.md](results/mitigator/README.md).

## Evaluation

The manual label check found 76 of 79 stored labels correct, an accuracy of 96.2%. The 95% Wilson interval runs
from 89.4% to 98.7%. This check pools all guidelines, so it does not estimate accuracy for any one guideline.
Read the complete [evaluation](EVALUATION.md) and [model card](MODEL_CARD.md) for metrics, methods and
limitations.

Headline results:

| Measure | Result |
|---|---|
| ModernBERT 4,096 guideline accuracy and macro F1, SEAD-4 | 0.970 and 0.839 |
| ModernBERT 4,096 guideline accuracy and macro F1, Directive | 0.967 and 0.801 |
| ModernBERT 4,096 guideline accuracy and macro F1, unknown | 0.978 and 0.848 |
| Composed ModernBERT 4,096 outcome accuracy and macro F1, default cutoffs | 0.835 and 0.824 |
| Fine-tuned mitigator macro average precision, AUC and F1 | 0.936, 0.872 and 0.890 |
| Hand-labelled retrieval precision at 5 and mean reciprocal rank | 0.480 and 0.601 |
| Extractor hand check precision and recall | 1.000 and 0.925 |
| Traceability supported findings | 78 of 100, 78.0% |
| Final quote resolution | 1,339 of 1,339, 100% |
| Frozen split leakage baseline accuracy | 0.824 |

The retrieval rule baseline scored a precision at 5 of 0.356 and a mean reciprocal rank of 0.457. The mitigator
word-count baseline scored a macro average precision of 0.943 and an F1 of 0.891. The label check accuracy
applies to the stored labels overall. It is not a correction factor for any model score.

## Retrieval

Precedent search is in [src/retrieval.py](src/retrieval.py) and [src/bm25.py](src/bm25.py). It indexes 24,238
qualified cases in `Challenge_Data/precedents_metadata.parquet`. It joins two signals with Reciprocal Rank
Fusion, with `k=60`.

- **Dense search.** `Challenge_Data/precedents.faiss` holds the mean of the `BAAI/bge-small-en-v1.5` paragraph
  embeddings over the findings of fact, normalized to unit length. The embeddings have 384 dimensions, and the
  index type is `IndexFlatIP`.
- **BM25.** `Challenge_Data/precedents_bm25.pkl.gz` is an Okapi BM25 inverted index. It keeps docket numbers and
  `AG ¶` citations as tokens.

**Relevance rule.** We fixed the rule before labelling. A candidate precedent is relevant only when it is not
the query case itself, it shares at least one guideline with the query, and it matches the query's FOR or
AGAINST ruling on at least one shared guideline.

**Benchmark.** The test set has 50 stratified queries in `Challenge_Data/retrieval_queries_50.json`. They cover
12 guidelines, B through M. 26 are AGAINST and 24 are FOR. 39 are in the SEAD-4 regime, 5 in the Directive
regime and 6 in the unknown regime. On 250 hand-labelled hits, hybrid search scored a precision at 5 of 0.480
and a mean reciprocal rank of 0.601. The hand labels agreed with the automatic rule 86.0% of the time.

Under the automatic rule alone, the scores were:

| Search mode | Precision at 5 | Mean reciprocal rank |
|---|---:|---:|
| Hybrid | 0.356 | 0.457 |
| BM25 | 0.376 | 0.526 |
| Dense | 0.316 | 0.394 |

See [results/retrieval_eval.md](results/retrieval_eval.md).

These commands rebuild the indexes and score the search again:

```bash
python -m src.retrieval --build      # rebuilds precedents.faiss and precedents_metadata.parquet
python -c "from src.bm25 import BM25_INDEX_PATH, get_bm25_index; BM25_INDEX_PATH.unlink(missing_ok=True); get_bm25_index()"
python -m src.query_set --eval       # benchmark dense, bm25, hybrid under the rule
python -m src.query_set --score-labels Challenge_Data/retrieval_relevance_labels.csv
```

## App and dashboard

Both pages are Streamlit apps. Neither needs an API key or a GPU. Install the pinned packages in
[requirements.txt](requirements.txt), then run the command from the repository root.

```bash
streamlit run app/dashboard.py
streamlit run app/analyzer.py
```

The dashboard, [app/dashboard.py](app/dashboard.py), reads the cleaned pool through
[src/dashboard_data.py](src/dashboard_data.py). The sidebar filters by label tier, citation regime and decision
year. The page shows outcome counts, the share of FOR and AGAINST rulings, the label tiers for each guideline,
and the data before and after cleaning. A decision year comes from the decision date. The dashboard leaves a
decision with no date out of the year range. It does not fill the year from the docket number.

The analyzer, [app/analyzer.py](app/analyzer.py), reads the 10 cached documents in `results/demo/`. In the
sidebar you pick a case by case number and date. The page shows the case header, the guidelines at issue, the
calibrated confidence, the recommendation, and the cited conditions with the source text around each quote. It
also shows similar precedents and the rationale. A toggle shows all 13 guidelines. Precedent scores are rank
fusion scores, such as 0.033, and not percentages. The page marks the similarity notes and the rationale as
written by the language model named in `provenance.llm_model`. That model gives no prediction and no
confidence. The heads give both.

The same page accepts a decision PDF or pasted text and runs it through [src/pipeline.py](src/pipeline.py). A
cached pool case returns at once. New text uses the ModernBERT heads when `runs/modernbert-4096/best_model.pt`
is present, and the TF-IDF heads otherwise. The page shows `provenance.heads_model`. New text gets no language
model quotes, notes or rationale. Precedent search for a new decision needs `BAAI/bge-small-en-v1.5` in the
Hugging Face cache, so run the app online once. After that the app runs offline. To run it offline, set
`HF_HUB_OFFLINE=1` and leave out the `.env` file.

## Extractor

[src/conditions.py](src/conditions.py) finds the Guideline F conditions a judge cites and records the character
offsets of each citation. It reads the analysis and conclusions, so its hits are labels and not features for the
heads. It does not read the POLICIES section.

The extractor reads three citation forms:

- SEAD-4 citations, such as `AG ¶ 19(a)` and `¶ 20(b)`, and a list or range under one paragraph.
- Directive 5220.6 citations, such as `E2.A6.1.2.1` and `E2.A6.1.3.1`. A heading with no final number is not a
  condition.
- Short forms that do not name the paragraph, such as `DC 1` and `MC 3`, and short forms that do, such as
  `MC 20(a)`. The extractor ties the numbered short forms to Guideline F by where they sit and by the case's
  regime and date.

Section 4 of [PROJECT_PLAN.md](PROJECT_PLAN.md) gives the coverage of the 13,119 Guideline F cases. With the
SEAD-4 and Directive patterns, the extractor reads 9,415 of 11,251 SEAD-4 cases, 83.7%, and 735 of 937
Directive cases, 78.4%. The same patterns read 62 of 931 unknown-regime cases, 6.7%. The short forms raise the
unknown-regime coverage to 669 of 931, 72%. The other 262 unknown-regime cases, 28%, cite a condition in a form
the extractor does not read. This gap is a stated limitation.

The hand check is in [Challenge_Data/CONDITIONS_CHECK.md](Challenge_Data/CONDITIONS_CHECK.md). On the 20
decisions in the cases file, precision is 1.00 overall and in each regime. The extractor found 74 codes and got
0 wrong. Recall is 0.925 overall. Recall is 1.00 for SEAD-4 and Directive and 0.50 for the unknown-regime rows,
because one decision cites `DC (a)` and `MC (a)` through `MC (d)` with no paragraph number. Of the 30
numbered-form hits, 29 are correct, 0.967. All 30 numbered-form hits drawn only from unknown-regime cases are
correct. These results support the claim about numbered forms. The cases file does not show that the extractor
finds every unknown-regime citation.

## Continuous integration and tests

[![CI](https://github.com/Break-Through-Tech/A3-Consulting-1A-adjudicative-guidelines-analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/Break-Through-Tech/A3-Consulting-1A-adjudicative-guidelines-analyzer/actions/workflows/ci.yml)

The [GitHub Actions workflow](.github/workflows/ci.yml) runs on Python 3.14 for every push and pull request to
`main`. It runs four commands:

1. `pre-commit run --all-files --show-diff-on-failure` checks trailing whitespace, end-of-file newlines, YAML
   syntax and file size. It skips `Challenge_Data/` and `results/`.
2. `python -m src.validate` checks the dataset schema, the balance of the frozen split, the indexes, and the
   offsets of condition and language model quotes.
3. `python -m src.pipeline --fit-fallback` trains the TF-IDF fallback heads into `runs/pipeline/`.
4. `pytest` runs the full test suite through [pytest.ini](pytest.ini) and [tests/_harness.py](tests/_harness.py).

To run the same checks on your machine, run these commands from the repository root:

```bash
python -m src.pipeline --fit-fallback
pytest
# or run a single suite directly:
python tests/test_retrieval.py
```

## Code highlights

| File | What it does |
|---|---|
| [src/pipeline.py](src/pipeline.py) | Runs one decision end to end and returns the SEAD-4 JSON document through `analyze()`. |
| [src/schema.py](src/schema.py) | Defines the output document and checks that every quote matches `full_text` at its offsets. |
| [src/dataset.py](src/dataset.py) | `load_cases()` loads the trainable pool with its frozen split. |
| [src/segment.py](src/segment.py) | Finds each section of a decision, so verdict text stays out of the features. |
| [src/heads/](src/heads/) | Trains, calibrates and publishes the ModernBERT guideline heads. |
| [src/conditions.py](src/conditions.py) | Finds cited Guideline F conditions with rules and records their offsets. |
| [src/llm/](src/llm/) | Runs batch extraction, similarity notes and rationales. `verify.py` drops any quote it can't find. |
| [src/retrieval.py](src/retrieval.py), [src/bm25.py](src/bm25.py) | Runs dense and BM25 precedent search and joins them with Reciprocal Rank Fusion. |
| [src/validate.py](src/validate.py) | Runs the data, split, index and offset checks in the GitHub Actions workflow. |
| [app/analyzer.py](app/analyzer.py), [app/dashboard.py](app/dashboard.py) | The two Streamlit pages. |

## Discussion and reflection

**What worked.**

- The longer context raised the scores. ModernBERT at 4,096 tokens beat Legal-BERT at 512 tokens by 0.07 to 0.13
  macro F1 in every regime. The exploratory analysis showed that 98% of decisions run past 512 tokens.
- The leakage checks passed. The features hold no verdict text, all 1,339 final quotes resolve, and the
  extractor hand check found a precision of 1.00.
- Hybrid search found useful precedents. Hand labels gave a precision at 5 of 0.480, higher than the automatic
  rule's 0.356, because reviewers could read rulings that the dataset was missing.
- The judge-name swap changed few outcomes. A harsh or lenient judge's name in front of a case flipped at most
  0.7% of outcomes. An invented control name flipped 1.0%.

**What didn't work as well, and why.**

- The rare guidelines A, I, K, L and M stay weak because they have few examples. Guideline A has 3 directional
  findings, so we report these heads with caveats, and the A head never predicts at issue.
- The composed outcome is close to a direct TF-IDF outcome model, at 0.835 against 0.824 accuracy. Guidelines F
  and E decide most outcomes, and simple word features already capture them.
- Under the automatic rule, BM25 alone scored higher than hybrid search, with a precision at 5 of 0.376 against
  0.356. We hand-labelled only the hybrid hits, so we can't yet compare the methods by hand.
- The extractor misses 262 of 931 unknown-regime Guideline F cases, which cite conditions in forms it doesn't
  read.
- Directive-era cases score lower than SEAD-4 cases, because they follow a different legal standard and
  citation scheme.

## Next steps

- Hand-label the BM25 and dense hits, so people can compare the three search modes and not only the rule.
- Add labelled examples for the rare guidelines A, I, K, L and M, so we can report their heads without caveats.
- Teach the extractor the remaining short citation forms in unknown-regime decisions.
- Check the clusters that the temporal audit flagged, and adjust for the judge who heard each case.
- Extend prediction to appeal decisions once labels for them exist.

## Repository layout

```text
.
├── app/              Streamlit pages: analyzer.py and dashboard.py
├── src/              Library code: pipeline, schema, heads, language model layer, extractor, retrieval
├── notebooks/        Numbered scripts 01 to 05, the exploratory analysis report and its charts
├── Challenge_Data/   Cleaned dataset, frozen split, indexes, data card
├── results/          Committed outputs: metrics, demo cases, audits, heads
├── tests/            Test suite that pytest and the workflow run
├── EVALUATION.md     Full evaluation
├── MODEL_CARD.md     Model card for the ModernBERT heads
├── PROJECT_PLAN.md   Plan, schedule and decisions
└── requirements.txt  Pinned packages
```

## Team

| Name | GitHub | Main contributions |
|---|---|---|
| Rashed Alsaidi | [@rashedalsa](https://github.com/rashedalsa) | Data cleaning pipeline, project plan and dataset loader, ModernBERT and Legal-BERT guideline heads with calibration, language model layer and quote checker, end-to-end pipeline and schema, mitigator head, evaluation write-up and model card, judge-name and temporal audits |
| Brian Martinez Flores | [@BrianMF7](https://github.com/BrianMF7) | Exploratory data analysis and report, SEAD-4 condition code list, rule-based condition extractor and its hand check, Streamlit dashboard and analyzer pages |
| Samriddhi Dubey | [@samriddhicodes](https://github.com/samriddhicodes) | Baseline outcome predictor, three-way guideline classifier baseline, comparison of composed and direct outcomes, classifier metrics and calibration curves, final metrics, cleanlab label review, analyzer wiring |
| Aryan Sigdel | [@ryansigdel](https://github.com/ryansigdel) | Frozen train, validation and test split, data card, precedent search index, hybrid retrieval and the 50-query benchmark, GitHub Actions workflow and pre-commit checks |

## Acknowledgments

Thank you to Teneika Askew, our Challenge Advisor at A3 Consulting, to our AI Studio coach Shaun Figueiro, and
to Break Through Tech for the AI Studio program.

## License

This repository has no open-source license, so all rights are reserved by default. If the team picks a license
later, we will add it as a `LICENSE` file and link it here.
