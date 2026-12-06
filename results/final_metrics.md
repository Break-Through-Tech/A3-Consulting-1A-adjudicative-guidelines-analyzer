# Final metrics

Label-check accuracy: 96.2% (76 of 79); 95% interval 89.4% to 98.7%. Source: [label_check.md](label_check.md).

Classifier and routing metrics are measured against judge-ruled labels; composed-outcome metrics against final rulings; mitigator metrics against parser-extracted citations in judicial analysis/conclusions, not hand-checked labels. The label check estimates stored guideline-label accuracy; it is not a confidence interval for each model metric.

Test metrics use the frozen test split. Validation AP and cutoffs are identified as validation values and were selected without using test results. Blank/undefined metrics are shown as `n/a`.

## Classifier per guideline

ModernBERT-4096 test results from [modernbert-4096_report.csv](heads/modernbert-4096_report.csv). Thresholded direction metrics use the at-issue threshold and validation-tuned AGAINST cutoff in [direction_thresholds.json](heads/modernbert-4096/direction_thresholds.json); AUC/AP are threshold-independent. Defensible guidelines are listed first.

### Counts, cutoffs, and calibration

| Guideline | Tier | Regime | Known pairs | At issue / FOR / AGAINST (n) | At-issue cutoff | AGAINST cutoff | ECE before / after |
|---|---|---|---:|---:|---:|---:|---:|
| B | defensible | overall | 3,075 | 385 / 245 / 140 | 0.271 | 0.420 | 0.006/0.007 |
| B | defensible | sead4 | 2,491 | 288 / 192 / 96 | 0.271 | 0.420 | n/a/n/a |
| B | defensible | directive | 347 | 74 / 36 / 38 | 0.271 | 0.420 | n/a/n/a |
| B | defensible | unknown | 237 | 23 / 17 / 6 | 0.271 | 0.420 | n/a/n/a |
| C | defensible | overall | 3,105 | 139 / 88 / 51 | 0.434 | 0.470 | 0.005/0.005 |
| C | defensible | sead4 | 2,491 | 93 / 61 / 32 | 0.434 | 0.470 | n/a/n/a |
| C | defensible | directive | 363 | 38 / 21 / 17 | 0.434 | 0.470 | n/a/n/a |
| C | defensible | unknown | 251 | 8 / 6 / 2 | 0.434 | 0.470 | n/a/n/a |
| D | defensible | overall | 3,131 | 53 / 16 / 37 | 0.224 | 0.700 | 0.004/0.003 |
| D | defensible | sead4 | 2,498 | 45 / 13 / 32 | 0.224 | 0.700 | n/a/n/a |
| D | defensible | directive | 370 | 6 / 2 / 4 | 0.224 | 0.700 | n/a/n/a |
| D | defensible | unknown | 263 | 2 / 1 / 1 | 0.224 | 0.700 | n/a/n/a |
| E | defensible | overall | 3,036 | 840 / 332 / 508 | 0.383 | 0.550 | 0.019/0.017 |
| E | defensible | sead4 | 2,483 | 645 / 263 / 382 | 0.383 | 0.550 | n/a/n/a |
| E | defensible | directive | 326 | 136 / 38 / 98 | 0.383 | 0.550 | n/a/n/a |
| E | defensible | unknown | 227 | 59 / 31 / 28 | 0.383 | 0.550 | n/a/n/a |
| F | defensible | overall | 3,052 | 1,763 / 656 / 1,107 | 0.390 | 0.560 | 0.020/0.013 |
| F | defensible | sead4 | 2,487 | 1,591 / 591 / 1,000 | 0.390 | 0.560 | n/a/n/a |
| F | defensible | directive | 344 | 88 / 26 / 62 | 0.390 | 0.560 | n/a/n/a |
| F | defensible | unknown | 221 | 84 / 39 / 45 | 0.390 | 0.560 | n/a/n/a |
| G | defensible | overall | 3,117 | 217 / 89 / 128 | 0.088 | 0.670 | 0.007/0.005 |
| G | defensible | sead4 | 2,498 | 170 / 72 / 98 | 0.088 | 0.670 | n/a/n/a |
| G | defensible | directive | 362 | 36 / 14 / 22 | 0.088 | 0.670 | n/a/n/a |
| G | defensible | unknown | 257 | 11 / 3 / 8 | 0.088 | 0.670 | n/a/n/a |
| H | defensible | overall | 3,110 | 378 / 141 / 237 | 0.321 | 0.500 | 0.008/0.007 |
| H | defensible | sead4 | 2,497 | 333 / 129 / 204 | 0.321 | 0.500 | n/a/n/a |
| H | defensible | directive | 362 | 28 / 7 / 21 | 0.321 | 0.500 | n/a/n/a |
| H | defensible | unknown | 251 | 17 / 5 / 12 | 0.321 | 0.500 | n/a/n/a |
| J | defensible | overall | 3,080 | 348 / 140 / 208 | 0.336 | 0.580 | 0.011/0.010 |
| J | defensible | sead4 | 2,497 | 237 / 107 / 130 | 0.336 | 0.580 | n/a/n/a |
| J | defensible | directive | 342 | 80 / 18 / 62 | 0.336 | 0.580 | n/a/n/a |
| J | defensible | unknown | 241 | 31 / 15 / 16 | 0.336 | 0.580 | n/a/n/a |
| A | caveat | overall | 3,137 | 0 / 0 / 0 | 1.010 | 0.500 | 0.000/0.000 |
| A | caveat | sead4 | 2,500 | 0 / 0 / 0 | 1.010 | 0.500 | n/a/n/a |
| A | caveat | directive | 373 | 0 / 0 / 0 | 1.010 | 0.500 | n/a/n/a |
| A | caveat | unknown | 264 | 0 / 0 / 0 | 1.010 | 0.500 | n/a/n/a |
| I | caveat | overall | 3,136 | 27 / 11 / 16 | 0.182 | 0.730 | 0.003/0.002 |
| I | caveat | sead4 | 2,499 | 27 / 11 / 16 | 0.182 | 0.730 | n/a/n/a |
| I | caveat | directive | 373 | 0 / 0 / 0 | 0.182 | 0.730 | n/a/n/a |
| I | caveat | unknown | 264 | 0 / 0 / 0 | 0.182 | 0.730 | n/a/n/a |
| K | caveat | overall | 3,134 | 29 / 19 / 10 | 0.470 | 0.350 | 0.002/0.003 |
| K | caveat | sead4 | 2,500 | 25 / 15 / 10 | 0.470 | 0.350 | n/a/n/a |
| K | caveat | directive | 372 | 4 / 4 / 0 | 0.470 | 0.350 | n/a/n/a |
| K | caveat | unknown | 262 | 0 / 0 / 0 | 0.470 | 0.350 | n/a/n/a |
| L | caveat | overall | 3,136 | 5 / 3 / 2 | 0.012 | 0.180 | 0.000/0.000 |
| L | caveat | sead4 | 2,500 | 3 / 1 / 2 | 0.012 | 0.180 | n/a/n/a |
| L | caveat | directive | 372 | 1 / 1 / 0 | 0.012 | 0.180 | n/a/n/a |
| L | caveat | unknown | 264 | 1 / 1 / 0 | 0.012 | 0.180 | n/a/n/a |
| M | caveat | overall | 3,134 | 32 / 12 / 20 | 0.160 | 0.510 | 0.003/0.003 |
| M | caveat | sead4 | 2,499 | 31 / 11 / 20 | 0.160 | 0.510 | n/a/n/a |
| M | caveat | directive | 372 | 1 / 1 / 0 | 0.160 | 0.510 | n/a/n/a |
| M | caveat | unknown | 263 | 0 / 0 / 0 | 0.160 | 0.510 | n/a/n/a |

### Ranking and directional metrics

FOR/AGAINST P/R/F1 are listed in that order. F1 is calculated from the report's precision and recall. AUC and average precision use judge-ruled test labels.

| Guideline | Tier | Regime | Routing AUC | Direction AUC | Direction AP | FOR P/R/F1 at 0.5 | AGAINST P/R/F1 at 0.5 | FOR P/R/F1 tuned | AGAINST P/R/F1 tuned |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| B | defensible | overall | 0.996 | 0.805 | 0.723 | 0.733/0.829/0.778 | 0.664/0.593/0.626 | 0.763/0.751/0.757 | 0.602/0.693/0.645 |
| B | defensible | sead4 | 0.996 | 0.796 | 0.690 | 0.729/0.854/0.787 | 0.641/0.521/0.575 | 0.763/0.771/0.767 | 0.569/0.646/0.605 |
| B | defensible | directive | 1.000 | 0.762 | 0.765 | 0.667/0.667/0.667 | 0.700/0.737/0.718 | 0.688/0.611/0.647 | 0.682/0.789/0.732 |
| B | defensible | unknown | 0.994 | 0.941 | 0.896 | 0.938/0.882/0.909 | 0.714/0.833/0.769 | 0.933/0.824/0.875 | 0.625/0.833/0.714 |
| C | defensible | overall | 0.993 | 0.739 | 0.657 | 0.653/0.750/0.698 | 0.595/0.490/0.538 | 0.670/0.739/0.703 | 0.565/0.510/0.536 |
| C | defensible | sead4 | 0.991 | 0.713 | 0.610 | 0.658/0.787/0.716 | 0.591/0.406/0.481 | 0.671/0.770/0.718 | 0.520/0.406/0.456 |
| C | defensible | directive | 0.997 | 0.689 | 0.690 | 0.571/0.571/0.571 | 0.556/0.588/0.571 | 0.600/0.571/0.585 | 0.579/0.647/0.611 |
| C | defensible | unknown | 1.000 | 1.000 | 1.000 | 0.857/1.000/0.923 | 1.000/1.000/1.000 | 0.857/1.000/0.923 | 1.000/1.000/1.000 |
| D | defensible | overall | 0.999 | 0.698 | 0.831 | 0.500/0.062/0.111 | 0.632/0.973/0.766 | 0.375/0.562/0.450 | 0.771/0.730/0.750 |
| D | defensible | sead4 | 0.999 | 0.774 | 0.890 | 0.500/0.077/0.133 | 0.646/0.969/0.775 | 0.391/0.692/0.500 | 0.852/0.719/0.780 |
| D | defensible | directive | 1.000 | 0.250 | 0.608 | 0.000/0.000/0.000 | 0.571/1.000/0.727 | 0.000/0.000/0.000 | 0.500/0.750/0.600 |
| D | defensible | unknown | 1.000 | 1.000 | 1.000 | 0.000/0.000/0.000 | 0.500/1.000/0.667 | 0.000/0.000/0.000 | 0.500/1.000/0.667 |
| E | defensible | overall | 0.988 | 0.822 | 0.866 | 0.669/0.596/0.631 | 0.738/0.833/0.783 | 0.631/0.639/0.635 | 0.750/0.787/0.768 |
| E | defensible | sead4 | 0.988 | 0.811 | 0.851 | 0.651/0.597/0.623 | 0.729/0.822/0.772 | 0.611/0.639/0.625 | 0.738/0.767/0.752 |
| E | defensible | directive | 0.982 | 0.808 | 0.909 | 0.625/0.526/0.571 | 0.798/0.847/0.822 | 0.600/0.553/0.575 | 0.802/0.827/0.814 |
| E | defensible | unknown | 0.992 | 0.939 | 0.918 | 0.913/0.677/0.778 | 0.684/0.929/0.788 | 0.885/0.742/0.807 | 0.743/0.929/0.825 |
| F | defensible | overall | 0.997 | 0.955 | 0.972 | 0.863/0.808/0.835 | 0.888/0.926/0.907 | 0.852/0.825/0.838 | 0.896/0.917/0.906 |
| F | defensible | sead4 | 0.997 | 0.956 | 0.972 | 0.865/0.805/0.834 | 0.890/0.927/0.908 | 0.854/0.819/0.836 | 0.896/0.918/0.907 |
| F | defensible | directive | 0.997 | 0.930 | 0.968 | 0.833/0.769/0.800 | 0.853/0.935/0.892 | 0.815/0.846/0.830 | 0.877/0.919/0.898 |
| F | defensible | unknown | 0.991 | 0.957 | 0.970 | 0.850/0.872/0.861 | 0.889/0.889/0.889 | 0.854/0.897/0.875 | 0.909/0.889/0.899 |
| G | defensible | overall | 0.994 | 0.768 | 0.818 | 0.570/0.506/0.536 | 0.646/0.797/0.713 | 0.507/0.764/0.610 | 0.718/0.578/0.641 |
| G | defensible | sead4 | 0.996 | 0.753 | 0.816 | 0.565/0.486/0.522 | 0.634/0.796/0.706 | 0.514/0.750/0.610 | 0.713/0.582/0.640 |
| G | defensible | directive | 0.983 | 0.805 | 0.805 | 0.818/0.643/0.720 | 0.679/0.864/0.760 | 0.579/0.786/0.667 | 0.700/0.636/0.667 |
| G | defensible | unknown | 0.991 | 0.833 | 0.947 | 0.167/0.333/0.222 | 0.714/0.625/0.667 | 0.300/1.000/0.462 | 1.000/0.375/0.545 |
| H | defensible | overall | 0.996 | 0.814 | 0.862 | 0.709/0.589/0.643 | 0.751/0.852/0.798 | 0.709/0.589/0.643 | 0.751/0.852/0.798 |
| H | defensible | sead4 | 0.996 | 0.809 | 0.852 | 0.720/0.597/0.653 | 0.746/0.848/0.794 | 0.720/0.597/0.653 | 0.746/0.848/0.794 |
| H | defensible | directive | 0.998 | 0.884 | 0.965 | 0.500/0.286/0.364 | 0.731/0.905/0.809 | 0.500/0.286/0.364 | 0.731/0.905/0.809 |
| H | defensible | unknown | 0.998 | 0.967 | 0.987 | 0.667/0.800/0.727 | 0.909/0.833/0.870 | 0.667/0.800/0.727 | 0.909/0.833/0.870 |
| J | defensible | overall | 0.992 | 0.733 | 0.776 | 0.590/0.421/0.492 | 0.594/0.793/0.679 | 0.556/0.529/0.542 | 0.608/0.716/0.658 |
| J | defensible | sead4 | 0.993 | 0.749 | 0.756 | 0.613/0.458/0.524 | 0.538/0.769/0.633 | 0.592/0.570/0.581 | 0.558/0.700/0.621 |
| J | defensible | directive | 0.995 | 0.681 | 0.872 | 0.385/0.278/0.323 | 0.788/0.839/0.812 | 0.316/0.333/0.324 | 0.783/0.758/0.770 |
| J | defensible | unknown | 0.977 | 0.650 | 0.659 | 0.714/0.333/0.455 | 0.500/0.812/0.619 | 0.636/0.467/0.538 | 0.500/0.688/0.579 |
| A | caveat | overall | n/a | n/a | n/a | n/a/n/a/n/a | n/a/n/a/n/a | n/a/n/a/n/a | n/a/n/a/n/a |
| A | caveat | sead4 | n/a | n/a | n/a | n/a/n/a/n/a | n/a/n/a/n/a | n/a/n/a/n/a | n/a/n/a/n/a |
| A | caveat | directive | n/a | n/a | n/a | n/a/n/a/n/a | n/a/n/a/n/a | n/a/n/a/n/a | n/a/n/a/n/a |
| A | caveat | unknown | n/a | n/a | n/a | n/a/n/a/n/a | n/a/n/a/n/a | n/a/n/a/n/a | n/a/n/a/n/a |
| I | caveat | overall | 1.000 | 0.716 | 0.816 | 0.600/0.545/0.571 | 0.632/0.750/0.686 | 0.450/0.818/0.581 | 0.667/0.375/0.480 |
| I | caveat | sead4 | 1.000 | 0.716 | 0.816 | 0.600/0.545/0.571 | 0.667/0.750/0.706 | 0.474/0.818/0.600 | 0.667/0.375/0.480 |
| I | caveat | directive | n/a | n/a | n/a | n/a/n/a/n/a | n/a/n/a/n/a | n/a/n/a/n/a | n/a/n/a/n/a |
| I | caveat | unknown | n/a | n/a | n/a | n/a/n/a/n/a | n/a/n/a/n/a | n/a/n/a/n/a | n/a/n/a/n/a |
| K | caveat | overall | 0.983 | 0.858 | 0.796 | 0.722/0.684/0.703 | 0.750/0.300/0.429 | 0.867/0.684/0.765 | 0.714/0.500/0.588 |
| K | caveat | sead4 | 0.982 | 0.847 | 0.806 | 0.667/0.667/0.667 | 0.750/0.300/0.429 | 0.833/0.667/0.741 | 0.714/0.500/0.588 |
| K | caveat | directive | 0.994 | n/a | n/a | 1.000/0.750/0.857 | n/a/n/a/n/a | 1.000/0.750/0.857 | n/a/n/a/n/a |
| K | caveat | unknown | n/a | n/a | n/a | n/a/n/a/n/a | n/a/n/a/n/a | n/a/n/a/n/a | n/a/n/a/n/a |
| L | caveat | overall | 0.968 | 0.833 | 0.833 | 0.000/0.000/0.000 | 0.000/0.000/0.000 | 0.000/0.000/0.000 | 0.000/0.000/0.000 |
| L | caveat | sead4 | 0.970 | 0.500 | 0.833 | 0.000/0.000/0.000 | 0.000/0.000/0.000 | 0.000/0.000/0.000 | 0.000/0.000/0.000 |
| L | caveat | directive | 0.943 | n/a | n/a | 0.000/0.000/0.000 | n/a/n/a/n/a | 0.000/0.000/0.000 | n/a/n/a/n/a |
| L | caveat | unknown | 0.981 | n/a | n/a | 0.000/0.000/0.000 | n/a/n/a/n/a | 0.000/0.000/0.000 | n/a/n/a/n/a |
| M | caveat | overall | 0.999 | 0.708 | 0.844 | 0.538/0.583/0.560 | 0.600/0.600/0.600 | 0.500/0.583/0.538 | 0.579/0.550/0.564 |
| M | caveat | sead4 | 0.999 | 0.705 | 0.849 | 0.545/0.545/0.545 | 0.600/0.600/0.600 | 0.500/0.545/0.522 | 0.579/0.550/0.564 |
| M | caveat | directive | 1.000 | n/a | n/a | 1.000/1.000/1.000 | n/a/n/a/n/a | 1.000/1.000/1.000 | n/a/n/a/n/a |
| M | caveat | unknown | n/a | n/a | n/a | n/a/n/a/n/a | n/a/n/a/n/a | n/a/n/a/n/a | n/a/n/a/n/a |

## Routing

Model routing beside the keyword baseline, from the same test report. Each pair is precision/recall for predicting whether a guideline is at issue.

| Guideline | Regime | At-issue cases (n) | Model P/R | Keyword P/R |
|---|---|---:|---:|---:|
| B | overall | 385 | 0.940/0.982 | 0.960/0.821 |
| B | sead4 | 288 | 0.934/0.983 | 0.945/0.778 |
| B | directive | 74 | 0.961/0.986 | 1.000/0.959 |
| B | unknown | 23 | 0.957/0.957 | 1.000/0.913 |
| C | overall | 139 | 0.902/0.928 | 0.922/0.763 |
| C | sead4 | 93 | 0.905/0.925 | 0.903/0.699 |
| C | directive | 38 | 0.897/0.921 | 0.944/0.895 |
| C | unknown | 8 | 0.889/1.000 | 1.000/0.875 |
| D | overall | 53 | 0.847/0.943 | 0.935/0.811 |
| D | sead4 | 45 | 0.840/0.933 | 0.946/0.778 |
| D | directive | 6 | 0.857/1.000 | 0.857/1.000 |
| D | unknown | 2 | 1.000/1.000 | 1.000/1.000 |
| E | overall | 840 | 0.925/0.957 | 0.939/0.789 |
| E | sead4 | 645 | 0.918/0.957 | 0.933/0.775 |
| E | directive | 136 | 0.956/0.956 | 0.960/0.882 |
| E | unknown | 59 | 0.934/0.966 | 0.956/0.729 |
| F | overall | 1,763 | 0.990/0.993 | 0.994/0.784 |
| F | sead4 | 1,591 | 0.992/0.992 | 0.997/0.782 |
| F | directive | 88 | 0.957/1.000 | 0.964/0.920 |
| F | unknown | 84 | 0.976/0.988 | 0.983/0.690 |
| G | overall | 217 | 0.886/0.968 | 0.918/0.829 |
| G | sead4 | 170 | 0.897/0.976 | 0.910/0.829 |
| G | directive | 36 | 0.872/0.944 | 1.000/0.889 |
| G | unknown | 11 | 0.769/0.909 | 0.778/0.636 |
| H | overall | 378 | 0.956/0.976 | 0.950/0.812 |
| H | sead4 | 333 | 0.959/0.976 | 0.958/0.814 |
| H | directive | 28 | 0.933/1.000 | 0.857/0.857 |
| H | unknown | 17 | 0.941/0.941 | 1.000/0.706 |
| J | overall | 348 | 0.849/0.922 | 0.890/0.793 |
| J | sead4 | 237 | 0.816/0.916 | 0.860/0.776 |
| J | directive | 80 | 0.962/0.950 | 0.986/0.887 |
| J | unknown | 31 | 0.848/0.903 | 0.875/0.677 |
| A | overall | 0 | n/a/n/a | n/a/n/a |
| A | sead4 | 0 | n/a/n/a | n/a/n/a |
| A | directive | 0 | n/a/n/a | n/a/n/a |
| A | unknown | 0 | n/a/n/a | n/a/n/a |
| I | overall | 27 | 0.897/0.963 | 0.920/0.852 |
| I | sead4 | 27 | 0.929/0.963 | 0.920/0.852 |
| I | directive | 0 | n/a/n/a | n/a/n/a |
| I | unknown | 0 | n/a/n/a | n/a/n/a |
| K | overall | 29 | 0.909/0.690 | 1.000/0.759 |
| K | sead4 | 25 | 0.895/0.680 | 1.000/0.760 |
| K | directive | 4 | 1.000/0.750 | 1.000/0.750 |
| K | unknown | 0 | n/a/n/a | n/a/n/a |
| L | overall | 5 | 0.019/0.200 | 1.000/0.600 |
| L | sead4 | 3 | 0.023/0.333 | 1.000/0.333 |
| L | directive | 1 | 0.000/0.000 | 1.000/1.000 |
| L | unknown | 1 | 0.000/0.000 | 1.000/1.000 |
| M | overall | 32 | 0.818/0.844 | 1.000/0.625 |
| M | sead4 | 31 | 0.839/0.839 | 1.000/0.613 |
| M | directive | 1 | 1.000/1.000 | 1.000/1.000 |
| M | unknown | 0 | n/a/n/a | n/a/n/a |

## Composed vs. direct outcome

Metrics from [composed_vs_direct_outcome_by_regime.csv](../composed_vs_direct_outcome_by_regime.csv). ModernBERT-4096 0.5 uses the default direction cutoff; the tuned row applies every guideline cutoff from `direction_thresholds.json`. The TF-IDF direct head is trained separately from the guideline heads.

| Regime | Method | Cases | Accuracy | DENIED P/R/F1 | GRANTED P/R/F1 | Macro F1 |
|---|---|---:|---:|---:|---:|---:|
| overall | ModernBERT-4096 composed (0.5 direction cutoff) | 3,133 | 0.835 | 0.859/0.879/0.869 | 0.794/0.764/0.779 | 0.824 |
| overall | ModernBERT-4096 composed (tuned direction cutoffs) | 3,133 | 0.831 | 0.859/0.871/0.865 | 0.784/0.767/0.776 | 0.820 |
| overall | TF-IDF composed | 3,133 | 0.821 | 0.861/0.848/0.855 | 0.758/0.776/0.767 | 0.811 |
| overall | TF-IDF direct | 3,133 | 0.824 | 0.891/0.815/0.852 | 0.735/0.838/0.783 | 0.817 |
| sead4 | ModernBERT-4096 composed (0.5 direction cutoff) | 2,496 | 0.845 | 0.868/0.886/0.877 | 0.805/0.777/0.790 | 0.834 |
| sead4 | ModernBERT-4096 composed (tuned direction cutoffs) | 2,496 | 0.840 | 0.867/0.878/0.872 | 0.793/0.777/0.785 | 0.829 |
| sead4 | TF-IDF composed | 2,496 | 0.833 | 0.875/0.854/0.865 | 0.768/0.799/0.783 | 0.824 |
| sead4 | TF-IDF direct | 2,496 | 0.837 | 0.900/0.830/0.864 | 0.751/0.847/0.796 | 0.830 |
| directive | ModernBERT-4096 composed (0.5 direction cutoff) | 373 | 0.772 | 0.786/0.877/0.829 | 0.739/0.594/0.659 | 0.744 |
| directive | ModernBERT-4096 composed (tuned direction cutoffs) | 373 | 0.788 | 0.805/0.877/0.839 | 0.752/0.638/0.690 | 0.765 |
| directive | TF-IDF composed | 373 | 0.772 | 0.791/0.868/0.828 | 0.730/0.609/0.664 | 0.746 |
| directive | TF-IDF direct | 373 | 0.775 | 0.851/0.779/0.813 | 0.671/0.768/0.716 | 0.765 |
| unknown | ModernBERT-4096 composed (0.5 direction cutoff) | 264 | 0.833 | 0.892/0.810/0.849 | 0.768/0.865/0.814 | 0.831 |
| unknown | ModernBERT-4096 composed (tuned direction cutoffs) | 264 | 0.814 | 0.877/0.791/0.832 | 0.746/0.847/0.793 | 0.812 |
| unknown | TF-IDF composed | 264 | 0.773 | 0.835/0.758/0.795 | 0.704/0.793/0.746 | 0.770 |
| unknown | TF-IDF direct | 264 | 0.773 | 0.866/0.719/0.786 | 0.686/0.847/0.758 | 0.772 |

## Mitigator head

The fine-tuned ModernBERT-4096 head is compared with the frozen-embedding and word-count baselines in [mitigator/README.md](mitigator/README.md). Metrics measure agreement with parser-extracted condition citations from analysis/conclusions, not whether the judge applied the condition or whether it mitigated the concern. The model input is `text_features`; the macro row averages classes with a defined metric.

| Model | Validation AP | Test AP | Test AUC | Test F1 |
|---|---:|---:|---:|---:|
| Fine-tuned ModernBERT | 0.942 | 0.936 | 0.872 | 0.890 |
| Frozen ModernBERT | 0.875 | 0.880 | 0.780 | 0.852 |
| Word counts | 0.948 | 0.943 | 0.890 | 0.891 |
| Always yes | 0.737 | 0.734 | 0.500 | 0.833 |

This is one run with one seed. The fine-tuned head is selected to reuse the guideline classifier; word counts scored higher on validation AP.

Test metrics by regime from [mitigator/metrics.csv](mitigator/metrics.csv):

| Regime | Class | Cases | Positives | Precision | Recall | F1 | AP | AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| overall | AG ¶ 20(a) | 1,774 | 1,392 | 0.930 | 0.935 | 0.933 | 0.971 | 0.919 |
| overall | AG ¶ 20(b) | 1,774 | 1,595 | 0.915 | 0.987 | 0.950 | 0.976 | 0.836 |
| overall | AG ¶ 20(c) | 1,774 | 1,278 | 0.830 | 0.950 | 0.886 | 0.944 | 0.873 |
| overall | AG ¶ 20(d) | 1,774 | 1,525 | 0.906 | 0.971 | 0.937 | 0.972 | 0.866 |
| overall | AG ¶ 20(e) | 1,774 | 718 | 0.728 | 0.766 | 0.746 | 0.819 | 0.868 |
| overall | macro | 1,774 | n/a | 0.862 | 0.922 | 0.890 | 0.936 | 0.872 |
| sead4 | AG ¶ 20(a) | 1,572 | 1,327 | 0.932 | 0.949 | 0.940 | 0.974 | 0.894 |
| sead4 | AG ¶ 20(b) | 1,572 | 1,447 | 0.931 | 0.992 | 0.961 | 0.979 | 0.824 |
| sead4 | AG ¶ 20(c) | 1,572 | 1,200 | 0.840 | 0.956 | 0.894 | 0.951 | 0.862 |
| sead4 | AG ¶ 20(d) | 1,572 | 1,387 | 0.919 | 0.976 | 0.947 | 0.977 | 0.865 |
| sead4 | AG ¶ 20(e) | 1,572 | 708 | 0.728 | 0.768 | 0.748 | 0.820 | 0.843 |
| sead4 | macro | 1,572 | n/a | 0.870 | 0.928 | 0.898 | 0.940 | 0.858 |
| directive | AG ¶ 20(a) | 109 | 38 | 0.828 | 0.632 | 0.716 | 0.812 | 0.818 |
| directive | AG ¶ 20(b) | 109 | 80 | 0.774 | 0.900 | 0.832 | 0.861 | 0.680 |
| directive | AG ¶ 20(c) | 109 | 36 | 0.623 | 0.917 | 0.742 | 0.720 | 0.867 |
| directive | AG ¶ 20(d) | 109 | 76 | 0.770 | 0.882 | 0.822 | 0.868 | 0.770 |
| directive | AG ¶ 20(e) | 109 | 0 | n/a | n/a | n/a | n/a | n/a |
| directive | macro | 109 | n/a | 0.749 | 0.832 | 0.778 | 0.815 | 0.784 |
| unknown | AG ¶ 20(a) | 93 | 27 | 0.950 | 0.704 | 0.809 | 0.902 | 0.956 |
| unknown | AG ¶ 20(b) | 93 | 68 | 0.788 | 0.985 | 0.876 | 0.919 | 0.811 |
| unknown | AG ¶ 20(c) | 93 | 42 | 0.773 | 0.810 | 0.791 | 0.816 | 0.864 |
| unknown | AG ¶ 20(d) | 93 | 62 | 0.800 | 0.968 | 0.876 | 0.884 | 0.839 |
| unknown | AG ¶ 20(e) | 93 | 10 | 0.750 | 0.600 | 0.667 | 0.777 | 0.971 |
| unknown | macro | 93 | n/a | 0.812 | 0.813 | 0.804 | 0.860 | 0.888 |

## Mitigator label-count note

The run found 12,516 cited cases after dropping 603 of 13,119 Guideline F cases with no extracted citation; none of the labels lacked an embedding. The extractor produced case counts of `AG ¶ 20(a)` 9,835, `AG ¶ 20(b)` 11,112, `AG ¶ 20(c)` 9,161, `AG ¶ 20(d)` 10,789, `AG ¶ 20(e)` 5,185.

These current case-level parser counts substantially exceed the earlier section 4 planning estimates (6,855 / 6,663 / 5,075 / 4,882 / 2,842). They are not directly comparable: this run counts parser-returned codes from analysis/conclusions, including list/range and short-form parsing and Directive mappings, while the plan reports earlier citation counts. The size of the difference, especially for 20(d), is flagged rather than attributed to any one parser feature.
