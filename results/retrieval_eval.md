# Retrieval precision@5 and MRR

The hand labels are `Challenge_Data/retrieval_relevance_labels.csv`, the `labels` tab of the Retrieval relevance labels sheet. They cover 250 hybrid-search hits, the top 5 for each of the 50 queries in `Challenge_Data/retrieval_queries_50.json`.

The relevance rule was fixed before labelling. A candidate precedent is relevant only when it is not the query case itself, shares at least one guideline with the query, and has the same FOR or AGAINST ruling as the query on at least one shared guideline. A candidate with no ruling on any shared guideline is not relevant.

P@5 is the relevant hits in a query's top 5 divided by 5. MRR is 1 over the rank of the query's first relevant hit, or 0 when none is relevant. Each is averaged over queries. The rule columns score the same hits with `rule_relevant` from `Challenge_Data/retrieval_annotation_tasks.json`.

| Regime | Queries | Human P@5 | Human MRR | Rule P@5 | Rule MRR |
|---|---|---|---|---|---|
| overall | 50 | 0.480 | 0.601 | 0.356 | 0.457 |
| sead4 | 39 | 0.456 | 0.554 | 0.354 | 0.447 |
| directive | 5 | 0.520 | 0.800 | 0.200 | 0.350 |
| unknown | 6 | 0.600 | 0.742 | 0.500 | 0.617 |

The hand label and the rule agree on 215 of 250 hits, 86.0%.

The dataset has no FOR or AGAINST ruling for the query case of Q07, Q20, Q27 and Q30, although each decision states its rulings. The reviewers read the rulings from the decisions and marked 8 of these 20 hits relevant. The rule needs the dataset's ruling, so it scores all 20 as 0.

## Dense and BM25, rule only

Only the hybrid hits were labelled by hand, so dense and BM25 are scored with the rule alone, from `Challenge_Data/retrieval_benchmark_results.json`.

| Mode | Queries | Rule P@5 | Rule MRR |
|---|---|---|---|
| dense | 50 | 0.316 | 0.394 |
| bm25 | 50 | 0.376 | 0.526 |
