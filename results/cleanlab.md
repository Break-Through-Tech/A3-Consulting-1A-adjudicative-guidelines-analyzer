# Cleanlab review of regex-fallback labels

## Method

Loaded 21,959 formal-label cases and 6,142 `regex_fallback` cases through `load_cases`. For each of the 13 guideline heads, a TF-IDF three-way classifier (`NOT_AT_ISSUE`, `FOR`, `AGAINST`) was evaluated with 5-fold cross-validation (seed 42) to produce out-of-fold probabilities. A final model per guideline was then fitted on all known formal labels and applied to the fallback cases.

Run environment: Python 3.13, scikit-learn 1.7.2, cleanlab 2.9.0. The project pins Python 3.14 and scikit-learn 1.9.0; rerun with those pins before treating these exploratory counts as final.

For cleanlab, `FOR` and `AGAINST` probabilities were summed into a binary at-issue probability. The weak label is whether the regex-fallback row lists that guideline. `find_label_issues(filter_by="prune_by_noise_rate")` flags candidate row-guideline pairs for review; it does not change any stored label. The formal-label rows with no direction for a listed guideline are masked, matching the TF-IDF baseline.

The OOF macro F1 is weak for several low-support heads, including A (0.333), L (0.388), M (0.556), I (0.609) and K (0.624). Cleanlab assumes useful predicted probabilities, so these heads' flags are especially low-confidence review suggestions, not recovered labels.

## Results by guideline

| Guideline | Formal labels | OOF accuracy | OOF macro F1 | Regex candidates | Flagged | Flagged candidates | Flagged absent | Kept |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 21,958 | 1.000 | 0.333 | 956 | 670 | 670 | 0 | 5,472 |
| B | 21,502 | 0.959 | 0.815 | 1,106 | 44 | 23 | 21 | 6,098 |
| C | 21,695 | 0.947 | 0.675 | 518 | 139 | 18 | 121 | 6,003 |
| D | 21,907 | 0.986 | 0.640 | 203 | 133 | 92 | 41 | 6,009 |
| E | 21,159 | 0.853 | 0.738 | 2,337 | 1,276 | 953 | 323 | 4,866 |
| F | 21,193 | 0.907 | 0.890 | 2,932 | 101 | 61 | 40 | 6,041 |
| G | 21,762 | 0.962 | 0.731 | 656 | 284 | 214 | 70 | 5,858 |
| H | 21,763 | 0.952 | 0.798 | 862 | 351 | 286 | 65 | 5,791 |
| I | 21,952 | 0.992 | 0.609 | 39 | 26 | 18 | 8 | 6,116 |
| J | 21,517 | 0.896 | 0.649 | 1,517 | 848 | 572 | 276 | 5,294 |
| K | 21,941 | 0.989 | 0.624 | 70 | 64 | 31 | 33 | 6,078 |
| L | 21,948 | 0.995 | 0.388 | 25 | 24 | 3 | 21 | 6,118 |
| M | 21,936 | 0.983 | 0.556 | 76 | 75 | 36 | 39 | 6,067 |

Cleanlab reviewed 79,846 row-guideline pairs (6,142 cases by 13 guidelines). The review queue contains 20 flagged and 20 kept pairs, each from a distinct source URL, in [cleanlab_review.csv](cleanlab_review.csv).

## Manual PDF check

The PDF host returned HTTP 403 for a source URL during this run. Only 10 unrelated PDFs were available locally; none matched the sampled cases. Therefore the direct-PDF hand check is not complete: 0 of 20 flagged and 0 of 20 kept rows were verified against PDFs. The CSV is a review queue, not evidence of manual verification. Do not treat cleanlab flags as corrected labels until the requested samples have been checked against the source PDFs.

Reproduce the model and review queue with `python -m src.cleanlab_recovery` after installing the pinned requirements.
