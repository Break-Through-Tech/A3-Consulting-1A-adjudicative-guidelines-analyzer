# Evaluation

This report uses the frozen test split and the completed label, traceability, retrieval and extractor checks.

## Labels

Every guideline metric uses the judge-ruled `guideline_findings` labels, never the keyword tier. Code reads
these labels from each decision's formal findings. The extraction scores use the rule-based extractor as
truth instead. The outcome comparison uses the case outcome.

A guideline that is at issue with no FOR or AGAINST ruling stays out of the metrics. The manual check is
described in [LABEL_CHECK.md](Challenge_Data/LABEL_CHECK.md).

Stored-label accuracy was 96.2% (76/79; 95% Wilson interval 89.4% to 98.7%), from
[label_check.md](results/label_check.md). This pooled estimate is not a per-guideline accuracy claim.

## Split

The frozen split is in [splits.parquet](Challenge_Data/splits.parquet). The sizes also appear in
[PROJECT_PLAN.md](PROJECT_PLAN.md) §10.

| Train | Validation | Test |
|---|---|---|
| 15,685 | 3,137 | 3,137 |

## Classifier

The reporting tiers come from [PROJECT_PLAN.md](PROJECT_PLAN.md) §3. The counts are directional
findings in the trainable pool.

| Tier | Guidelines and counts |
|---|---|
| Defensible | B 2,667, C 924, D 386, E 5,906, F 12,353, G 1,467, H 2,667, J 2,415 |
| Caveat | A 3, I 186, K 207, L 29, M 202 |

Defensible macro F1 averages the eight defensible guidelines. The classifier tables predict the likelier
direction, not the tuned cutoffs below. The two source files count distinct case numbers under test cases.

All four models by regime, from [comparison.csv](results/heads/comparison.csv).

| Regime | Model | Test cases | Defensible macro F1 | Macro F1 | Accuracy | Routing F1 | FOR F1 | AGAINST F1 |
|---|---|---|---|---|---|---|---|---|
| sead4 | TF-IDF baseline | 2,495 | 0.751 | 0.814 | 0.961 | 0.908 | 0.678 | 0.776 |
| sead4 | Legal-BERT 512 | 2,495 | 0.689 | 0.726 | 0.951 | 0.948 | 0.567 | 0.618 |
| sead4 | ModernBERT 2,048 | 2,495 | 0.764 | 0.828 | 0.968 | 0.953 | 0.698 | 0.791 |
| sead4 | ModernBERT 4,096 | 2,495 | 0.765 | 0.839 | 0.970 | 0.952 | 0.715 | 0.810 |
| directive | TF-IDF baseline | 373 | 0.713 | 0.752 | 0.950 | 0.883 | 0.538 | 0.732 |
| directive | Legal-BERT 512 | 373 | 0.682 | 0.727 | 0.956 | 0.960 | 0.494 | 0.691 |
| directive | ModernBERT 2,048 | 373 | 0.757 | 0.790 | 0.965 | 0.955 | 0.592 | 0.784 |
| directive | ModernBERT 4,096 | 373 | 0.752 | 0.801 | 0.967 | 0.950 | 0.608 | 0.801 |
| unknown | TF-IDF baseline | 264 | 0.726 | 0.786 | 0.967 | 0.873 | 0.667 | 0.701 |
| unknown | Legal-BERT 512 | 264 | 0.654 | 0.722 | 0.963 | 0.898 | 0.599 | 0.576 |
| unknown | ModernBERT 2,048 | 264 | 0.785 | 0.824 | 0.976 | 0.942 | 0.722 | 0.754 |
| unknown | ModernBERT 4,096 | 264 | 0.795 | 0.848 | 0.978 | 0.932 | 0.754 | 0.794 |

ModernBERT-4096 by regime, from [modernbert-4096_summary.csv](results/heads/modernbert-4096_summary.csv).
A pair is one case and one guideline.

| Regime | Test cases | Pairs | Accuracy | Micro F1 | Macro F1 | Defensible macro F1 | Macro average precision |
|---|---|---|---|---|---|---|---|
| sead4 | 2,495 | 32,440 | 0.970 | 0.970 | 0.839 | 0.765 | 0.904 |
| directive | 373 | 4,678 | 0.967 | 0.967 | 0.801 | 0.752 | 0.851 |
| unknown | 264 | 3,265 | 0.978 | 0.978 | 0.848 | 0.795 | 0.917 |

| Regime | Class | Pairs | Precision | Recall | F1 | Average precision |
|---|---|---|---|---|---|---|
| sead4 | at issue | 3,488 | 0.934 | 0.970 | 0.952 | 0.985 |
| sead4 | FOR | 1,466 | 0.728 | 0.702 | 0.715 | 0.815 |
| sead4 | AGAINST | 2,022 | 0.775 | 0.847 | 0.810 | 0.897 |
| directive | at issue | 492 | 0.937 | 0.963 | 0.950 | 0.975 |
| directive | FOR | 168 | 0.649 | 0.571 | 0.608 | 0.699 |
| directive | AGAINST | 324 | 0.763 | 0.843 | 0.801 | 0.855 |
| unknown | at issue | 236 | 0.908 | 0.958 | 0.932 | 0.965 |
| unknown | FOR | 118 | 0.782 | 0.729 | 0.754 | 0.868 |
| unknown | AGAINST | 118 | 0.734 | 0.864 | 0.794 | 0.882 |

Per-guideline results with their counts are in [modernbert-4096.csv](results/heads/modernbert-4096.csv).

## Calibration and cutoffs

ECE before and after temperature scaling is measured on test and comes from
[calibration.json](results/heads/modernbert-4096/calibration.json). The AGAINST cutoffs are tuned on
validation and come from
[direction_thresholds.json](results/heads/modernbert-4096/direction_thresholds.json). Counts and AUC come
from [modernbert-4096_report.csv](results/heads/modernbert-4096_report.csv).

| Guideline | ECE before | ECE after | AGAINST cutoff | Test FOR | Test AGAINST | Routing AUC | Direction AUC | Reliability |
|---|---|---|---|---|---|---|---|---|
| A | 0.0004 | 0.0000 | 0.50 | 0 | 0 |  |  |  |
| B | 0.0064 | 0.0068 | 0.42 | 245 | 140 | 0.996 | 0.805 | [plot](results/heads/modernbert-4096/plots/reliability_B.png) |
| C | 0.0051 | 0.0054 | 0.47 | 88 | 51 | 0.993 | 0.739 | [plot](results/heads/modernbert-4096/plots/reliability_C.png) |
| D | 0.0038 | 0.0031 | 0.70 | 16 | 37 | 0.999 | 0.698 | [plot](results/heads/modernbert-4096/plots/reliability_D.png) |
| E | 0.0189 | 0.0171 | 0.55 | 332 | 508 | 0.988 | 0.822 | [plot](results/heads/modernbert-4096/plots/reliability_E.png) |
| F | 0.0200 | 0.0129 | 0.56 | 656 | 1,107 | 0.997 | 0.955 | [plot](results/heads/modernbert-4096/plots/reliability_F.png) |
| G | 0.0067 | 0.0048 | 0.67 | 89 | 128 | 0.994 | 0.768 | [plot](results/heads/modernbert-4096/plots/reliability_G.png) |
| H | 0.0078 | 0.0067 | 0.50 | 141 | 237 | 0.996 | 0.814 | [plot](results/heads/modernbert-4096/plots/reliability_H.png) |
| I | 0.0025 | 0.0016 | 0.73 | 11 | 16 | 1.000 | 0.716 |  |
| J | 0.0107 | 0.0096 | 0.58 | 140 | 208 | 0.992 | 0.733 | [plot](results/heads/modernbert-4096/plots/reliability_J.png) |
| K | 0.0023 | 0.0026 | 0.35 | 19 | 10 | 0.983 | 0.858 |  |
| L | 0.0003 | 0.0000 | 0.18 | 3 | 2 | 0.968 | 0.833 |  |
| M | 0.0033 | 0.0030 | 0.51 | 12 | 20 | 0.999 | 0.708 |  |

A blank cell means the test split cannot support that number or no plot exists. The pooled curve over all
13 heads is in [reliability_pooled.png](results/heads/modernbert-4096/plots/reliability_pooled.png).

![Pooled reliability curve](results/heads/modernbert-4096/plots/reliability_pooled.png)

## Routing baseline

The keyword baseline calls a guideline at issue when `text_features` contains `Guideline` followed by its letter,
case-sensitive, or the guideline's name in any case. Both methods are scored against the judge-ruled labels
on test. These numbers come from
[modernbert-4096_report.csv](results/heads/modernbert-4096_report.csv).

| Guideline | Regime | At issue | Model precision | Model recall | Keyword precision | Keyword recall |
|---|---|---|---|---|---|---|
| B | overall | 385 | 0.940 | 0.982 | 0.960 | 0.821 |
| B | sead4 | 288 | 0.934 | 0.983 | 0.945 | 0.778 |
| B | directive | 74 | 0.961 | 0.986 | 1.000 | 0.959 |
| B | unknown | 23 | 0.957 | 0.957 | 1.000 | 0.913 |
| C | overall | 139 | 0.902 | 0.928 | 0.922 | 0.763 |
| C | sead4 | 93 | 0.905 | 0.925 | 0.903 | 0.699 |
| C | directive | 38 | 0.897 | 0.921 | 0.944 | 0.895 |
| C | unknown | 8 | 0.889 | 1.000 | 1.000 | 0.875 |
| D | overall | 53 | 0.847 | 0.943 | 0.935 | 0.811 |
| D | sead4 | 45 | 0.840 | 0.933 | 0.946 | 0.778 |
| D | directive | 6 | 0.857 | 1.000 | 0.857 | 1.000 |
| D | unknown | 2 | 1.000 | 1.000 | 1.000 | 1.000 |
| E | overall | 840 | 0.925 | 0.957 | 0.939 | 0.789 |
| E | sead4 | 645 | 0.918 | 0.957 | 0.933 | 0.775 |
| E | directive | 136 | 0.956 | 0.956 | 0.960 | 0.882 |
| E | unknown | 59 | 0.934 | 0.966 | 0.956 | 0.729 |
| F | overall | 1,763 | 0.990 | 0.993 | 0.994 | 0.784 |
| F | sead4 | 1,591 | 0.992 | 0.992 | 0.997 | 0.782 |
| F | directive | 88 | 0.957 | 1.000 | 0.964 | 0.920 |
| F | unknown | 84 | 0.976 | 0.988 | 0.983 | 0.690 |
| G | overall | 217 | 0.886 | 0.968 | 0.918 | 0.829 |
| G | sead4 | 170 | 0.897 | 0.976 | 0.910 | 0.829 |
| G | directive | 36 | 0.872 | 0.944 | 1.000 | 0.889 |
| G | unknown | 11 | 0.769 | 0.909 | 0.778 | 0.636 |
| H | overall | 378 | 0.956 | 0.976 | 0.950 | 0.812 |
| H | sead4 | 333 | 0.959 | 0.976 | 0.958 | 0.814 |
| H | directive | 28 | 0.933 | 1.000 | 0.857 | 0.857 |
| H | unknown | 17 | 0.941 | 0.941 | 1.000 | 0.706 |
| J | overall | 348 | 0.849 | 0.922 | 0.890 | 0.793 |
| J | sead4 | 237 | 0.816 | 0.916 | 0.860 | 0.776 |
| J | directive | 80 | 0.962 | 0.950 | 0.986 | 0.887 |
| J | unknown | 31 | 0.848 | 0.903 | 0.875 | 0.677 |

The plan expected keyword precision of 0.90 to 0.99 and recall of about 0.8 on B, E, F, G, H and J. Overall,
keyword precision on those six is between 0.890 and 0.994, and recall is between
0.784 and 0.829.

## Composed vs. direct

A composed prediction is DENIED when any guideline head says AGAINST, and GRANTED otherwise. The direct
prediction is a separately trained TF-IDF outcome head. The default ModernBERT-4096 row picks the likelier
direction; the tuned row applies the validation-tuned AGAINST cutoffs. These numbers come from
[composed_vs_direct_outcome_by_regime.csv](composed_vs_direct_outcome_by_regime.csv).

| Regime | Cases | Method | Accuracy | Macro F1 |
|---|---|---|---|---|
| overall | 3,133 | TF-IDF composed | 0.821 | 0.811 |
| overall | 3,133 | ModernBERT-4096 composed | 0.835 | 0.824 |
| overall | 3,133 | ModernBERT-4096 composed, tuned | 0.831 | 0.820 |
| overall | 3,133 | TF-IDF direct | 0.824 | 0.817 |
| sead4 | 2,496 | TF-IDF composed | 0.833 | 0.824 |
| sead4 | 2,496 | ModernBERT-4096 composed | 0.845 | 0.834 |
| sead4 | 2,496 | ModernBERT-4096 composed, tuned | 0.840 | 0.829 |
| sead4 | 2,496 | TF-IDF direct | 0.837 | 0.830 |
| directive | 373 | TF-IDF composed | 0.772 | 0.746 |
| directive | 373 | ModernBERT-4096 composed | 0.772 | 0.744 |
| directive | 373 | ModernBERT-4096 composed, tuned | 0.788 | 0.765 |
| directive | 373 | TF-IDF direct | 0.775 | 0.765 |
| unknown | 264 | TF-IDF composed | 0.773 | 0.770 |
| unknown | 264 | ModernBERT-4096 composed | 0.833 | 0.831 |
| unknown | 264 | ModernBERT-4096 composed, tuned | 0.814 | 0.812 |
| unknown | 264 | TF-IDF direct | 0.773 | 0.772 |

The default ModernBERT-4096 composition has the best overall accuracy. Tuned direction cutoffs improve
the Directive result but reduce overall and unknown-regime scores. The detailed table, including per-class
metrics, is in [final_metrics.md](results/final_metrics.md); reproduction details are in
[composed_vs_direct_outcome_results.txt](composed_vs_direct_outcome_results.txt).

## Mitigator head

The fine-tuned ModernBERT-4096 mitigator head scored macro test AP 0.936, AUC 0.872 and F1 0.890
across five conditions. The word-count baseline had higher test AP (0.943) and F1 (0.891); the
fine-tuned head is retained to reuse the guideline classifier. Per-condition and regime results are in
[mitigator/metrics.csv](results/mitigator/metrics.csv), and baseline comparisons are in
[mitigator/README.md](results/mitigator/README.md). These scores measure agreement with parser-extracted
condition citations, not whether a condition mitigated the concern.

## Extraction

### Rule-based coverage

These are the Guideline F coverage counts in [PROJECT_PLAN.md](PROJECT_PLAN.md) §4. They are rule-based
counts, not checked by hand.

| Regime | F cases | Extractable | Scheme |
|---|---|---|---|
| sead4 | 11,251 | 9,415, or 83.7% | `AG ¶ 19(x)` and `AG ¶ 20(x)` |
| directive | 937 | 735, or 78.4% | `E2.A6.1.2.x` and `E2.A6.1.3.x` |
| unknown | 931 | 62, or 6.7%, with these patterns | short forms |

With the short forms, the current extractor finds a condition in 669 of the 931 unknown cases and none in
262, as `python -m src.conditions` reports. [PROJECT_PLAN.md](PROJECT_PLAN.md) §6 says it finds no citation
in 603 F cases.

The 20-case hand check found 74 cited conditions, no wrong codes and 6 missed codes: precision 100% and
recall 92.5%. By regime, precision/recall were 100%/100% for SEAD-4, 100%/100% for Directive and
100%/50% for unknown. See [CONDITIONS_CHECK.md](Challenge_Data/CONDITIONS_CHECK.md).

### LLM pilot

Claude Haiku 5.5 ran on 50 cited SEAD-4 train cases. The truth is the rule-based extractor, so these are
automatic scores. The numbers come from [REPORT.md](results/llm/REPORT.md).

| Mode | Precision | Recall | F1 | Kept quotes | Dropped quotes |
|---|---|---|---|---|---|
| citation | 83.8% | 82.8% | 83.3% | 325 | 1 |
| blind | 82.4% | 77.7% | 80.0% | 311 | 0 |

### LLM run on test cases

The run covers test split Guideline F cases. The numbers come from [REPORT.md](results/llm/REPORT.md) and
[summary.json](results/llm/run/summary.json).

On the 100 cited cases run blind, the scores against the rule-based extractor are automatic.

| Scope | Cases | Precision | Recall | F1 |
|---|---|---|---|---|
| overall | 100 | 78.5% | 83.1% | 80.8% |
| sead4 | 94 | 79.8% | 83.4% | 81.6% |
| directive | 3 | 37.5% | 75.0% | 50.0% |
| unknown | 3 | 71.4% | 76.9% | 74.1% |

The 74 uncited cases have no truth, so they have no score. The model returned at least one kept quote for 56
of them, 340 quotes in all. The cited sample kept 661 quotes.

The quote check dropped 9 quotes.

| Group | Reason | Dropped |
|---|---|---|
| cited | contains_mask | 3 |
| cited | not_found | 2 |
| cited | restates_guideline | 1 |
| uncited | near_miss | 1 |
| uncited | restates_guideline | 2 |

## Labels, never features

The extractor reads post-verdict sections, so it gives labels, never features.

## Traceability pass rate

Overall, 78 of 100 reviewed findings supported their condition (78.0%; 95% Wilson interval 68.9% to
85.0%). The rule channel passed 34/50 (68%) and the LLM channel 44/50 (88%). Results by regime and
channel are in [traceability.md](results/traceability.md).

## Span check

This is an automatic check that each stored span matches `full_text` at its offsets. It does not show that a
span supports its condition. The current result comes from [span_check.md](results/span_check.md).

| Source | Spans | Resolved | Pass rate |
|---|---|---|---|
| Demo documents | 338 | 338 | 100% |
| LLM kept quotes | 1,001 | 1,001 | 100% |
| Total | 1,339 | 1,339 | 100% |

The final check resolved all 1,339 of 1,339 spans (100%). The breakdown is in
[span_check.md](results/span_check.md).

## Retrieval

On the 50 human-labelled queries, overall P@5 was 0.480 and MRR was 0.601. The rule-scored comparison
was 0.356 P@5 and 0.457 MRR. Regime breakdowns and the relevance definition are in
[retrieval_eval.md](results/retrieval_eval.md).

## Leakage test

The test retrains the outcome baseline on `text_features`. [PROJECT_PLAN.md](PROJECT_PLAN.md) §11 says
the score should stay near the leak-free result. A move toward the leaky score would mean verdict text is
back in the features.

The frozen-split retrain on `text_features` scored 0.824 test accuracy, matching the 0.824 reference
and passing the 0.03 tolerance. The negative checks reject both the leaky 0.957 score and the 0.620
majority baseline. See [test_leakage.py](tests/test_leakage.py) and
[updated-baseline-frozen-split.txt](updated-baseline-frozen-split.txt).

## Limitations

- The extractor reads no citation in 262 of the 931 unknown-regime F cases.
- Appeals are out of scope as a prediction target. Only 7 of 4,763 appeals carry the labels this approach needs,
  according to [PROJECT_PLAN.md](PROJECT_PLAN.md) §3.
- The tail heads are small. Pool counts come from [PROJECT_PLAN.md](PROJECT_PLAN.md) §3 and test counts
  from [modernbert-4096_report.csv](results/heads/modernbert-4096_report.csv).

| Guideline | Pool findings | Test pairs at issue |
|---|---|---|
| I | 186 | 27 |
| K | 207 | 29 |
| M | 202 | 32 |
| L | 29 | 5 |
| A | 3 | 0 |

## Stretch goal 5

Stretch goal 5 is fine-tuning a compact open LLM. We are consciously not pursuing it, as
[PROJECT_PLAN.md](PROJECT_PLAN.md) §6 says.
