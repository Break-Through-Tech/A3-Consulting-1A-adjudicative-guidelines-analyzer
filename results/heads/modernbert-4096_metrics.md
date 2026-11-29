# ModernBERT-4096 classifier metrics

Test probabilities are joined to the frozen test pool by `source_url` (3,137 test rows). Metrics below aggregate known (case, guideline) pairs; the full per-guideline metrics are in `modernbert-4096_metrics_by_regime.csv`.

Thresholds were selected on validation data. The at-issue PR curves evaluate test data and mark those fixed validation thresholds. Temperature scaling is per head; reliability curves include the eight defensible heads and their pooled curve.

| Regime | Accuracy | Macro F1 | Micro F1 | At-issue F1 | At-issue AP | Keyword routing precision | Keyword routing recall | Keyword routing F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sead4 | 0.970 | 0.839 | 0.970 | 0.952 | 0.985 | 0.932 | 0.801 | 0.862 |
| directive | 0.967 | 0.801 | 0.967 | 0.950 | 0.975 | 0.947 | 0.909 | 0.927 |
| unknown | 0.978 | 0.848 | 0.978 | 0.932 | 0.965 | 0.930 | 0.729 | 0.817 |

## Label-check accuracy

Pending: 0/79 rows currently have both the stored-label correctness and judge direction filled in. The measured accuracy and 95% interval cannot be reported until the label-check rows are completed and scored.

## Figures

- `modernbert-4096_reliability.png`
- `modernbert-4096_precision_recall.png`
