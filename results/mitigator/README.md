# Mitigator head

ModernBERT-4096, fine-tuned from the guideline checkpoint on five mitigating conditions.

    python -m src.mitigator_finetune --train    # train and write these files
    python -m src.mitigator_finetune            # score the saved model again

The model is `runs/mitigator/mitigator_modernbert.pt`. It is about 600 MB and not in git.
It holds the weights of epoch 3 of 3, the one with the best val average precision.
The pipeline and the app do not use this head.

## Label source

The labels are the Guideline F mitigating conditions a decision names, read by `src.conditions` from
the analysis and conclusions. A positive means the condition was named there, whether the judge quoted
it, applied it or rejected it. It does not mean the condition mitigated.
A Directive code counts as its SEAD-4 equivalent when it has one.
Those sections hold the verdict, so they are labels, never features. The input is `text_features`.
The scores measure agreement with these rule based labels, not with labels checked by hand.

## Counts

- Embeddings loaded: 13,119
- Guideline F cases: 13,119
- Dropped, no Guideline F citation: 603
- Dropped, no embedding: 0
- Cases used: 12,516. Train 8,963, val 1,779, test 1,774
- Cases citing `AG ¶ 20(a)`, a class: 9,835
- Cases citing `AG ¶ 20(b)`, a class: 11,112
- Cases citing `AG ¶ 20(c)`, a class: 9,161
- Cases citing `AG ¶ 20(d)`, a class: 10,789
- Cases citing `AG ¶ 20(e)`, a class: 5,185
- Cases citing `AG ¶ 20(f)`, no class: 887
- Cases citing `AG ¶ 20(g)`, no class: 1,619

The `20(f)` and `20(g)` counts are over every case with a citation.

## Compared with two baselines

Macro averages over the five classes, on the same cases and split. `comparison.csv` has every class.

- `fine-tuned ModernBERT` is this head.
- `frozen ModernBERT` is a logistic regression per class on fixed embeddings. See `frozen/`.
- `word counts` is a logistic regression per class on TF-IDF of words and word pairs.
- `always yes` predicts every class for every case.

| Model | Val AP | Test AP | Test AUC | Test F1 |
|---|---|---|---|---|
| fine-tuned ModernBERT | 0.942 | 0.936 | 0.872 | 0.890 |
| frozen ModernBERT | 0.875 | 0.880 | 0.780 | 0.852 |
| word counts | 0.948 | 0.943 | 0.890 | 0.891 |
| always yes | 0.737 | 0.734 | 0.500 | 0.833 |

One run with one seed.

The fine-tuned model is the head because the plan asks for one that reuses the guideline classifier.
It is not the best scorer. Word counts are higher on val average precision, 0.948 against 0.942.

## Test metrics by regime

A blank cell means there is nothing to measure. The macro average is over the classes with a value.
`metrics.csv` has these and the val rows. `thresholds.json` has each class's cutoff.

| Regime | Class | Cases | Positives | Precision | Recall | F1 | AP | AUC |
|---|---|---|---|---|---|---|---|---|
| overall | AG ¶ 20(a) | 1,774 | 1,392 | 0.930 | 0.935 | 0.933 | 0.971 | 0.919 |
| overall | AG ¶ 20(b) | 1,774 | 1,595 | 0.915 | 0.987 | 0.950 | 0.976 | 0.836 |
| overall | AG ¶ 20(c) | 1,774 | 1,278 | 0.830 | 0.950 | 0.886 | 0.944 | 0.873 |
| overall | AG ¶ 20(d) | 1,774 | 1,525 | 0.906 | 0.971 | 0.937 | 0.972 | 0.866 |
| overall | AG ¶ 20(e) | 1,774 | 718 | 0.728 | 0.766 | 0.746 | 0.819 | 0.868 |
| overall | macro | 1,774 |  | 0.862 | 0.922 | 0.890 | 0.936 | 0.872 |
| sead4 | AG ¶ 20(a) | 1,572 | 1,327 | 0.932 | 0.949 | 0.940 | 0.974 | 0.894 |
| sead4 | AG ¶ 20(b) | 1,572 | 1,447 | 0.931 | 0.992 | 0.961 | 0.979 | 0.824 |
| sead4 | AG ¶ 20(c) | 1,572 | 1,200 | 0.840 | 0.956 | 0.894 | 0.951 | 0.862 |
| sead4 | AG ¶ 20(d) | 1,572 | 1,387 | 0.919 | 0.976 | 0.947 | 0.977 | 0.865 |
| sead4 | AG ¶ 20(e) | 1,572 | 708 | 0.728 | 0.768 | 0.748 | 0.820 | 0.843 |
| sead4 | macro | 1,572 |  | 0.870 | 0.928 | 0.898 | 0.940 | 0.858 |
| directive | AG ¶ 20(a) | 109 | 38 | 0.828 | 0.632 | 0.716 | 0.812 | 0.818 |
| directive | AG ¶ 20(b) | 109 | 80 | 0.774 | 0.900 | 0.832 | 0.861 | 0.680 |
| directive | AG ¶ 20(c) | 109 | 36 | 0.623 | 0.917 | 0.742 | 0.720 | 0.867 |
| directive | AG ¶ 20(d) | 109 | 76 | 0.770 | 0.882 | 0.822 | 0.868 | 0.770 |
| directive | AG ¶ 20(e) | 109 | 0 |  |  |  |  |  |
| directive | macro | 109 |  | 0.749 | 0.832 | 0.778 | 0.815 | 0.784 |
| unknown | AG ¶ 20(a) | 93 | 27 | 0.950 | 0.704 | 0.809 | 0.902 | 0.956 |
| unknown | AG ¶ 20(b) | 93 | 68 | 0.788 | 0.985 | 0.876 | 0.919 | 0.811 |
| unknown | AG ¶ 20(c) | 93 | 42 | 0.773 | 0.810 | 0.791 | 0.816 | 0.864 |
| unknown | AG ¶ 20(d) | 93 | 62 | 0.800 | 0.968 | 0.876 | 0.884 | 0.839 |
| unknown | AG ¶ 20(e) | 93 | 10 | 0.750 | 0.600 | 0.667 | 0.777 | 0.971 |
| unknown | macro | 93 |  | 0.812 | 0.813 | 0.804 | 0.860 | 0.888 |
