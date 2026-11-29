# Guideline F extractor hand check

The cases file is 20 pool decisions (10 SEAD-4, 5 Directive, 5 unknown). A code counts as found when it is in `codes_found`. Wrong codes are ones the judge did not cite in the analysis or conclusions. Missed codes are Guideline F conditions the judge cited there that `codes_found` lacks. The POLICIES section is ignored.

Precision is `(found - wrong) / found`. Recall is `(found - wrong) / (found - wrong + missed)`.

| Regime | Found | Wrong | Missed | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| sead4 | 52 | 0 | 0 | 1.00 | 1.00 |
| directive | 16 | 0 | 0 | 1.00 | 1.00 |
| unknown | 6 | 0 | 6 | 1.00 | 0.50 |
| all | 74 | 0 | 6 | 1.00 | 0.925 |

The six missed codes are all in `06-17874`. The judge writes `DC (a)`, `DC (c)`, and `MC (a)` through `MC (d)` with no paragraph number.

The numbered file is 30 numbered-form hits from the whole pool. 29 are Y and 1 is N, so the share of Y is 0.967. The N is `01-24431`: `MC 1` is defined there as information unsubstantiated, not the financial condition that the behavior was not recent.

`conditions_check_numbered_unknown.csv` is 30 numbered-form hits drawn only from unknown-regime cases. All 30 are Y, so the share of Y is 1.00.

## Unknown-regime coverage claim

The claim holds for the numbered forms. All 30 sampled hits from unknown-regime cases are right. It does not show that every cited code is found. In the 5 unknown-regime decisions of the cases file, recall is 0.50, and all 6 missed codes are in one case.
