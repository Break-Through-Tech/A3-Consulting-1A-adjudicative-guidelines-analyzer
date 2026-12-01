# Mitigator head

    python -m src.mitigator --embeddings results/heads/modernbert-4096/mitigator_embeddings.npz

## Label source

The labels are the Guideline F mitigating conditions the judge cited, read by `src.conditions`
from the analysis and conclusions. A Directive code counts as its SEAD-4 equivalent when it has one.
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
| overall | AG ¶ 20(a) | 1,774 | 1,392 | 0.868 | 0.908 | 0.888 | 0.941 | 0.832 |
| overall | AG ¶ 20(b) | 1,774 | 1,595 | 0.906 | 0.991 | 0.946 | 0.957 | 0.754 |
| overall | AG ¶ 20(c) | 1,774 | 1,278 | 0.764 | 0.952 | 0.848 | 0.879 | 0.758 |
| overall | AG ¶ 20(d) | 1,774 | 1,525 | 0.871 | 0.982 | 0.924 | 0.958 | 0.795 |
| overall | AG ¶ 20(e) | 1,774 | 718 | 0.540 | 0.829 | 0.654 | 0.664 | 0.760 |
| overall | macro | 1,774 |  | 0.790 | 0.932 | 0.852 | 0.880 | 0.780 |
| sead4 | AG ¶ 20(a) | 1,572 | 1,327 | 0.885 | 0.925 | 0.904 | 0.948 | 0.792 |
| sead4 | AG ¶ 20(b) | 1,572 | 1,447 | 0.924 | 0.995 | 0.958 | 0.960 | 0.720 |
| sead4 | AG ¶ 20(c) | 1,572 | 1,200 | 0.790 | 0.960 | 0.866 | 0.891 | 0.735 |
| sead4 | AG ¶ 20(d) | 1,572 | 1,387 | 0.891 | 0.987 | 0.937 | 0.965 | 0.798 |
| sead4 | AG ¶ 20(e) | 1,572 | 708 | 0.553 | 0.832 | 0.664 | 0.671 | 0.727 |
| sead4 | macro | 1,572 |  | 0.808 | 0.940 | 0.866 | 0.887 | 0.754 |
| directive | AG ¶ 20(a) | 109 | 38 | 0.488 | 0.553 | 0.519 | 0.611 | 0.691 |
| directive | AG ¶ 20(b) | 109 | 80 | 0.750 | 0.938 | 0.833 | 0.873 | 0.708 |
| directive | AG ¶ 20(c) | 109 | 36 | 0.397 | 0.806 | 0.532 | 0.485 | 0.669 |
| directive | AG ¶ 20(d) | 109 | 76 | 0.720 | 0.947 | 0.818 | 0.827 | 0.650 |
| directive | AG ¶ 20(e) | 109 | 0 |  |  |  |  |  |
| directive | macro | 109 |  | 0.589 | 0.811 | 0.676 | 0.699 | 0.679 |
| unknown | AG ¶ 20(a) | 93 | 27 | 0.615 | 0.593 | 0.604 | 0.608 | 0.731 |
| unknown | AG ¶ 20(b) | 93 | 68 | 0.756 | 0.956 | 0.844 | 0.867 | 0.722 |
| unknown | AG ¶ 20(c) | 93 | 42 | 0.590 | 0.857 | 0.699 | 0.725 | 0.765 |
| unknown | AG ¶ 20(d) | 93 | 62 | 0.687 | 0.919 | 0.786 | 0.810 | 0.684 |
| unknown | AG ¶ 20(e) | 93 | 10 | 0.333 | 0.600 | 0.429 | 0.475 | 0.813 |
| unknown | macro | 93 |  | 0.596 | 0.785 | 0.672 | 0.697 | 0.743 |
