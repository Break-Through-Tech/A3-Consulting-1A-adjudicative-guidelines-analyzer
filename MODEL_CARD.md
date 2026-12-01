# Model card for the ModernBERT-4096 guideline heads

## Model details

- Base model `answerdotai/ModernBERT-base`, reading up to 4,096 tokens
- 13 three-way heads, one per guideline A to M, each predicting NOT_AT_ISSUE, FOR or AGAINST
- Temperature scaling per head
- Trained on Kaggle T4s in 6 h 15 min, as [PROJECT_PLAN.md](PROJECT_PLAN.md) §6 records

The training and evaluation commands are in [src/heads/README.md](src/heads/README.md).

## Intended use

Help a reader see which guidelines a DOHA decision turns on and which way. It doesn't decide a clearance.

## Out of scope

- Appeals
- Decisions from other agencies
- Deciding any real case

## Training data

The trainable pool has 21,959 rows, as [PROJECT_PLAN.md](PROJECT_PLAN.md) §4 records. It holds 21,952
hearings and 7 appeals. The model reads `text_features` only. The pool follows the frozen split in
[splits.parquet](Challenge_Data/splits.parquet), and the heads train on its 15,685 train rows.

## Evaluation data

The heads are scored on the 3,137 test cases of the frozen split in
[splits.parquet](Challenge_Data/splits.parquet).

## Metrics by regime

Stored-label accuracy in the manual check was 96.2% (76/79; 95% Wilson interval 89.4% to 98.7%).
See [label_check.md](results/label_check.md).

The metrics use the judge-ruled labels, which code reads from the formal findings. The pooled manual
check is not a per-guideline accuracy estimate. A pair is one case and one guideline. These tables predict
the likelier direction. They come
from [modernbert-4096_summary.csv](results/heads/modernbert-4096_summary.csv), which counts distinct case
numbers under test cases.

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

The reporting tiers come from [PROJECT_PLAN.md](PROJECT_PLAN.md) §3. The counts are directional
findings in the trainable pool.

| Tier | Guidelines and counts |
|---|---|
| Defensible | B 2,667, C 924, D 386, E 5,906, F 12,353, G 1,467, H 2,667, J 2,415 |
| Caveat | A 3, I 186, K 207, L 29, M 202 |

Never quote a caveat guideline without its count. Per-guideline results are in
[modernbert-4096.csv](results/heads/modernbert-4096.csv), and the tuned cutoffs are covered in
[EVALUATION.md](EVALUATION.md).

## Calibration

Each head has its own temperature, fit on validation. The probabilities are therefore calibrated on
validation, not on test. ECE below is measured on test. Scaling raised it for B, C and K and lowered it for
the other heads. These numbers come from
[calibration.json](results/heads/modernbert-4096/calibration.json).

| Guideline | Temperature | ECE before | ECE after |
|---|---|---|---|
| A | 0.355 | 0.0004 | 0.0000 |
| B | 1.058 | 0.0064 | 0.0068 |
| C | 1.031 | 0.0051 | 0.0054 |
| D | 0.932 | 0.0038 | 0.0031 |
| E | 1.111 | 0.0189 | 0.0171 |
| F | 1.116 | 0.0200 | 0.0129 |
| G | 1.136 | 0.0067 | 0.0048 |
| H | 1.104 | 0.0078 | 0.0067 |
| I | 0.737 | 0.0025 | 0.0016 |
| J | 1.065 | 0.0107 | 0.0096 |
| K | 0.945 | 0.0023 | 0.0026 |
| L | 1.037 | 0.0003 | 0.0000 |
| M | 0.909 | 0.0033 | 0.0030 |

The pooled reliability curve is in
[reliability_pooled.png](results/heads/modernbert-4096/plots/reliability_pooled.png).

## Caveats

- The labels come from regex over the judge's findings.
- The tail heads have few examples. The table below gives their counts.
- Directive-era and unknown-regime cases differ from SEAD-4 ones. Directive cases follow a different legal
  standard and citation scheme. Many unknown-regime cases cite conditions in short forms. The pool has
  17,428 sead4, 2,629 directive and 1,902 unknown rows, as [PROJECT_PLAN.md](PROJECT_PLAN.md) §4 records.

Pool counts come from [PROJECT_PLAN.md](PROJECT_PLAN.md) §3 and test counts from
[modernbert-4096_report.csv](results/heads/modernbert-4096_report.csv).

| Guideline | Pool findings | Test pairs at issue |
|---|---|---|
| I | 186 | 27 |
| K | 207 | 29 |
| M | 202 | 32 |
| L | 29 | 5 |
| A | 3 | 0 |
