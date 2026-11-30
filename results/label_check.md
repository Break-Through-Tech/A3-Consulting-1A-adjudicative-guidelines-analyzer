# Label check

50 cases drawn at random with a fixed seed, 79 stored guideline labels, each checked by hand against FORMAL FINDINGS in the decision.

A stored label is correct when the row reads Y and the judge direction equals the stored direction.
A filled judge_direction reads the row as Y, whatever guideline_correct says.

## Headline

stored-label accuracy 96.2% (76 of 79), 95% interval 89.4% to 98.7%.

## Results

Each rate shows its counts and its Wilson 95% interval.

| Measure | all | sead4 | directive | unknown |
|---|---|---|---|---|
| Stored-label accuracy, all rows | 96.2% (76/79), 95% interval 89.4% to 98.7% | 97.2% (69/71), 95% interval 90.3% to 99.2% | 100.0% (2/2), 95% interval 34.2% to 100.0% | 83.3% (5/6), 95% interval 43.6% to 97.0% |
| Accuracy, rows stored FOR or AGAINST | 98.7% (76/77), 95% interval 93.0% to 99.8% | 98.6% (69/70), 95% interval 92.3% to 99.7% | 100.0% (2/2), 95% interval 34.2% to 100.0% | 100.0% (5/5), 95% interval 56.6% to 100.0% |
| Guideline precision, rows read as Y | 100.0% (79/79), 95% interval 95.4% to 100.0% | 100.0% (71/71), 95% interval 94.9% to 100.0% | 100.0% (2/2), 95% interval 34.2% to 100.0% | 100.0% (6/6), 95% interval 61.0% to 100.0% |
| Direction accuracy, on the Y rows | 96.2% (76/79), 95% interval 89.4% to 98.7% | 97.2% (69/71), 95% interval 90.3% to 99.2% | 100.0% (2/2), 95% interval 34.2% to 100.0% | 83.3% (5/6), 95% interval 43.6% to 97.0% |
| Case-level accuracy | 94.0% (47/50), 95% interval 83.8% to 97.9% | 95.3% (41/43), 95% interval 84.5% to 98.7% | 100.0% (2/2), 95% interval 34.2% to 100.0% | 80.0% (4/5), 95% interval 37.6% to 96.4% |
| Missed guidelines | 0 in 0 cases | 0 in 0 cases | 0 in 0 cases | 0 in 0 cases |

A case is correct only when every one of its rows is correct and it has no missed guideline.

## Wrong rows

| Case | Case number | Guideline | Stored | Judge | Notes |
|---|---|---|---|---|---|
| 10 | 09-08529 | F Financial Considerations | FOR | AGAINST |  |
| 26 | 08-10106 | F Financial Considerations | none | AGAINST |  |
| 45 | 12-02548 | F Financial Considerations | none | FOR |  |

## Rows where a filled direction overrode the sheet

| Case | Case number | Guideline | Stored | guideline_correct | Judge |
|---|---|---|---|---|---|
| 45 | 12-02548 | F Financial Considerations | none | N | FOR |
