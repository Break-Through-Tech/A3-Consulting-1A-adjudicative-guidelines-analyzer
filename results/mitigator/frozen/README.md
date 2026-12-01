# Mitigator baseline on frozen embeddings

This is not the reported head. That one is `src.mitigator_finetune`, described in `../README.md`.

    python -m src.mitigator --embeddings results/heads/modernbert-4096/mitigator_embeddings.npz

## Label source

The labels are the Guideline F mitigating conditions a decision names, read by `src.conditions` from
the analysis and conclusions. A positive means the condition was named there, whether the judge quoted
it, applied it or rejected it. It does not mean the condition mitigated.
A Directive code counts as its SEAD-4 equivalent when it has one.
Those sections hold the verdict, so they are labels, never features. The features are the
ModernBERT-4096 embeddings of `text_features`.

## Counts

- Embeddings loaded: 13,119
- Guideline F cases: 13,119
- Dropped, no Guideline F citation: 603
- Dropped, no embedding: 0
- Cases used: 12,516 (train 8,963, val 1,779, test 1,774)
- Cases citing `AG ¶ 20(a)`, a class: 9,835
- Cases citing `AG ¶ 20(b)`, a class: 11,112
- Cases citing `AG ¶ 20(c)`, a class: 9,161
- Cases citing `AG ¶ 20(d)`, a class: 10,789
- Cases citing `AG ¶ 20(e)`, a class: 5,185
- Cases citing `AG ¶ 20(f)`, no class: 887
- Cases citing `AG ¶ 20(g)`, no class: 1,619

The `20(f)` and `20(g)` counts are over every case with a citation.

## Test metrics by regime

A blank cell means there is nothing to measure. The macro average is over the classes with a value.
`metrics.csv` has these and the val rows. `thresholds.json` has each class's C and cutoff.

| Regime | Class | Cases | Positives | Precision | Recall | F1 | AP | AUC |
|---|---|---|---|---|---|---|---|---|
| overall | AG ¶ 20(a) | 1,774 | 1,392 | 0.868 | 0.909 | 0.888 | 0.941 | 0.832 |
| overall | AG ¶ 20(b) | 1,774 | 1,595 | 0.906 | 0.991 | 0.946 | 0.957 | 0.754 |
| overall | AG ¶ 20(c) | 1,774 | 1,278 | 0.787 | 0.913 | 0.845 | 0.879 | 0.758 |
| overall | AG ¶ 20(d) | 1,774 | 1,525 | 0.871 | 0.982 | 0.924 | 0.958 | 0.795 |
| overall | AG ¶ 20(e) | 1,774 | 718 | 0.538 | 0.837 | 0.655 | 0.664 | 0.760 |
| overall | macro | 1,774 |  | 0.794 | 0.926 | 0.852 | 0.880 | 0.780 |
| sead4 | AG ¶ 20(a) | 1,572 | 1,327 | 0.885 | 0.925 | 0.905 | 0.948 | 0.792 |
| sead4 | AG ¶ 20(b) | 1,572 | 1,447 | 0.924 | 0.995 | 0.958 | 0.960 | 0.720 |
| sead4 | AG ¶ 20(c) | 1,572 | 1,200 | 0.806 | 0.922 | 0.860 | 0.891 | 0.736 |
| sead4 | AG ¶ 20(d) | 1,572 | 1,387 | 0.891 | 0.987 | 0.937 | 0.965 | 0.798 |
| sead4 | AG ¶ 20(e) | 1,572 | 708 | 0.550 | 0.839 | 0.664 | 0.671 | 0.727 |
| sead4 | macro | 1,572 |  | 0.811 | 0.934 | 0.865 | 0.887 | 0.754 |
| directive | AG ¶ 20(a) | 109 | 38 | 0.488 | 0.553 | 0.519 | 0.611 | 0.691 |
| directive | AG ¶ 20(b) | 109 | 80 | 0.750 | 0.938 | 0.833 | 0.873 | 0.707 |
| directive | AG ¶ 20(c) | 109 | 36 | 0.467 | 0.778 | 0.583 | 0.486 | 0.670 |
| directive | AG ¶ 20(d) | 109 | 76 | 0.720 | 0.947 | 0.818 | 0.827 | 0.650 |
| directive | AG ¶ 20(e) | 109 | 0 |  |  |  |  |  |
| directive | macro | 109 |  | 0.606 | 0.804 | 0.688 | 0.699 | 0.679 |
| unknown | AG ¶ 20(a) | 93 | 27 | 0.615 | 0.593 | 0.604 | 0.608 | 0.730 |
| unknown | AG ¶ 20(b) | 93 | 68 | 0.756 | 0.956 | 0.844 | 0.868 | 0.723 |
| unknown | AG ¶ 20(c) | 93 | 42 | 0.653 | 0.762 | 0.703 | 0.726 | 0.766 |
| unknown | AG ¶ 20(d) | 93 | 62 | 0.687 | 0.919 | 0.786 | 0.811 | 0.684 |
| unknown | AG ¶ 20(e) | 93 | 10 | 0.368 | 0.700 | 0.483 | 0.474 | 0.813 |
| unknown | macro | 93 |  | 0.616 | 0.786 | 0.684 | 0.697 | 0.743 |
