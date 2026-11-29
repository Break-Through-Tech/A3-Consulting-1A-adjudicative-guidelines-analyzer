# ModernBERT-4096 test metrics

Measured against the judge-ruled labels on the test split. A pair with no direction is left out.
AGAINST is predicted when `p_against / (p_for + p_against)` is above the cutoff. Cutoffs are tuned on val.

D's FOR recall is 0.062 at 0.5 and 0.562 at its tuned cutoff of 0.70, on 16 test FOR pairs.

## Defensible guidelines, overall

| Guideline | Cutoff | FOR n | AGAINST n | Routing AUC | Direction AUC | Direction AP | FOR P at 0.5 | FOR R at 0.5 | FOR P tuned | FOR R tuned | AGAINST P at 0.5 | AGAINST R at 0.5 | AGAINST P tuned | AGAINST R tuned |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B | 0.420 | 245 | 140 | 0.996 | 0.805 | 0.723 | 0.733 | 0.829 | 0.763 | 0.751 | 0.664 | 0.593 | 0.602 | 0.693 |
| C | 0.470 | 88 | 51 | 0.993 | 0.739 | 0.657 | 0.653 | 0.750 | 0.670 | 0.739 | 0.595 | 0.490 | 0.565 | 0.510 |
| D | 0.700 | 16 | 37 | 0.999 | 0.698 | 0.831 | 0.500 | 0.062 | 0.375 | 0.562 | 0.632 | 0.973 | 0.771 | 0.730 |
| E | 0.550 | 332 | 508 | 0.988 | 0.822 | 0.866 | 0.669 | 0.596 | 0.631 | 0.639 | 0.738 | 0.833 | 0.750 | 0.787 |
| F | 0.560 | 656 | 1107 | 0.997 | 0.955 | 0.972 | 0.863 | 0.808 | 0.852 | 0.825 | 0.888 | 0.926 | 0.896 | 0.917 |
| G | 0.670 | 89 | 128 | 0.994 | 0.768 | 0.818 | 0.570 | 0.506 | 0.507 | 0.764 | 0.646 | 0.797 | 0.718 | 0.578 |
| H | 0.500 | 141 | 237 | 0.996 | 0.814 | 0.862 | 0.709 | 0.589 | 0.709 | 0.589 | 0.751 | 0.852 | 0.751 | 0.852 |
| J | 0.580 | 140 | 208 | 0.992 | 0.733 | 0.776 | 0.590 | 0.421 | 0.556 | 0.529 | 0.594 | 0.793 | 0.608 | 0.716 |

## Routing beside the keyword baseline

| Guideline | Regime | Model precision | Model recall | Keyword precision | Keyword recall |
|---|---|---|---|---|---|
| B | overall | 0.940 | 0.982 | 0.960 | 0.821 |
| B | sead4 | 0.934 | 0.983 | 0.945 | 0.778 |
| B | directive | 0.961 | 0.986 | 1.000 | 0.959 |
| B | unknown | 0.957 | 0.957 | 1.000 | 0.913 |
| C | overall | 0.902 | 0.928 | 0.922 | 0.763 |
| C | sead4 | 0.905 | 0.925 | 0.903 | 0.699 |
| C | directive | 0.897 | 0.921 | 0.944 | 0.895 |
| C | unknown | 0.889 | 1.000 | 1.000 | 0.875 |
| D | overall | 0.847 | 0.943 | 0.935 | 0.811 |
| D | sead4 | 0.840 | 0.933 | 0.946 | 0.778 |
| D | directive | 0.857 | 1.000 | 0.857 | 1.000 |
| D | unknown | 1.000 | 1.000 | 1.000 | 1.000 |
| E | overall | 0.925 | 0.957 | 0.939 | 0.789 |
| E | sead4 | 0.918 | 0.957 | 0.933 | 0.775 |
| E | directive | 0.956 | 0.956 | 0.960 | 0.882 |
| E | unknown | 0.934 | 0.966 | 0.956 | 0.729 |
| F | overall | 0.990 | 0.993 | 0.994 | 0.784 |
| F | sead4 | 0.992 | 0.992 | 0.997 | 0.782 |
| F | directive | 0.957 | 1.000 | 0.964 | 0.920 |
| F | unknown | 0.976 | 0.988 | 0.983 | 0.690 |
| G | overall | 0.886 | 0.968 | 0.918 | 0.829 |
| G | sead4 | 0.897 | 0.976 | 0.910 | 0.829 |
| G | directive | 0.872 | 0.944 | 1.000 | 0.889 |
| G | unknown | 0.769 | 0.909 | 0.778 | 0.636 |
| H | overall | 0.956 | 0.976 | 0.950 | 0.812 |
| H | sead4 | 0.959 | 0.976 | 0.958 | 0.814 |
| H | directive | 0.933 | 1.000 | 0.857 | 0.857 |
| H | unknown | 0.941 | 0.941 | 1.000 | 0.706 |
| J | overall | 0.849 | 0.922 | 0.890 | 0.793 |
| J | sead4 | 0.816 | 0.916 | 0.860 | 0.776 |
| J | directive | 0.962 | 0.950 | 0.986 | 0.887 |
| J | unknown | 0.848 | 0.903 | 0.875 | 0.677 |

## Files this script writes

- `results/heads/modernbert-4096/direction_thresholds.json`
- `results/heads/modernbert-4096_report.csv`
- `results/heads/modernbert-4096_report.md`
- `results/heads/modernbert-4096/plots/pr_B.png`
- `results/heads/modernbert-4096/plots/reliability_B.png`
- `results/heads/modernbert-4096/plots/pr_C.png`
- `results/heads/modernbert-4096/plots/reliability_C.png`
- `results/heads/modernbert-4096/plots/pr_D.png`
- `results/heads/modernbert-4096/plots/reliability_D.png`
- `results/heads/modernbert-4096/plots/pr_E.png`
- `results/heads/modernbert-4096/plots/reliability_E.png`
- `results/heads/modernbert-4096/plots/pr_F.png`
- `results/heads/modernbert-4096/plots/reliability_F.png`
- `results/heads/modernbert-4096/plots/pr_G.png`
- `results/heads/modernbert-4096/plots/reliability_G.png`
- `results/heads/modernbert-4096/plots/pr_H.png`
- `results/heads/modernbert-4096/plots/reliability_H.png`
- `results/heads/modernbert-4096/plots/pr_J.png`
- `results/heads/modernbert-4096/plots/reliability_J.png`
- `results/heads/modernbert-4096/plots/reliability_pooled.png`
