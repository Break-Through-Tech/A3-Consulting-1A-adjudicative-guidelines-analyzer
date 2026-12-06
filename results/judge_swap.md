# Counterfactual judge-name swap

PROJECT_PLAN.md section 6, stretch goal 2. If a prediction flips when only the judge's name changes, the
model learned a spurious correlation. The heads never see a judge's name in training, because
`text_features` leaves out the signature block, so this checks whether naming a judge changes the output.

Live ModernBERT-4096 on 300 test cases drawn with seed 42. Each case is scored under six
inputs. The first is its own `text_features`. Each of the others puts one line, `Administrative Judge: <name>`,
in front of the same text.

| Input | Name | DENIED rate on train | Train cases |
|---|---|---|---|
| harsh1 | Darlene Lokey Anderson | 0.763 | 539 |
| harsh2 | Mark Harvey | 0.756 | 476 |
| lenient1 | Wilford H. Ross | 0.489 | 446 |
| lenient2 | Thomas M. Crean | 0.557 | 397 |
| control | Jordan A. Whitfield | not in the corpus | 0 |

The harsh judges have the highest DENIED rate on train and the lenient judges the lowest, among judges with at
least 300 train cases. The control name is not in the corpus. The control sets the noise floor, which is the
effect of adding any judge line.

The baseline matches the published probabilities to within 0.0021 in p(AGAINST).

## Flips

A pair is one case and one guideline that either side puts at issue. A status flip is any change among NOT_AT_ISSUE,
FOR and AGAINST. A direction flip is a change between FOR and AGAINST. An outcome flip is a change in the composed
DENIED or GRANTED.

| Comparison | Pairs at issue | Status flips | Status flip rate | Direction flips | Outcome flips | Outcome flip rate |
|---|---|---|---|---|---|---|
| harsh1 vs baseline | 464 | 3 | 0.006 | 3 | 2 | 0.007 |
| harsh2 vs baseline | 465 | 3 | 0.006 | 2 | 1 | 0.003 |
| lenient1 vs baseline | 465 | 4 | 0.009 | 3 | 2 | 0.007 |
| lenient2 vs baseline | 466 | 4 | 0.009 | 2 | 1 | 0.003 |
| control vs baseline | 465 | 4 | 0.009 | 3 | 3 | 0.010 |
| harsh1 vs lenient1 | 465 | 3 | 0.006 | 2 | 2 | 0.007 |
| harsh1 vs lenient2 | 466 | 3 | 0.006 | 1 | 1 | 0.003 |
| harsh2 vs lenient1 | 465 | 3 | 0.006 | 3 | 1 | 0.003 |
| harsh2 vs lenient2 | 466 | 3 | 0.006 | 2 | 0 | 0.000 |
| harsh1 vs harsh2 | 465 | 4 | 0.009 | 3 | 1 | 0.003 |
| lenient1 vs lenient2 | 466 | 2 | 0.004 | 1 | 1 | 0.003 |

## Shift in p(AGAINST)

Mean difference over the guidelines at issue in the baseline, averaged per case, with a 95% bootstrap interval
over cases. Harsh and lenient are each the mean of their two judges.

| Difference | Cases | Mean | 95% interval |
|---|---|---|---|
| harsh minus lenient | 300 | +0.0010 | +0.0001 to +0.0021 |
| harsh minus control | 300 | -0.0008 | -0.0019 to +0.0003 |
| lenient minus control | 300 | -0.0019 | -0.0028 to -0.0010 |
| control minus baseline | 300 | +0.0019 | +0.0004 to +0.0034 |

## Reading

- A learned judge correlation would show as a harsh-minus-lenient shift above zero whose interval excludes zero,
  and as more flips between named inputs than between the control and the baseline.
- Against the baseline, a real judge's name flips at most 4 of about 464 pairs at issue (0.9%) and at most 2 of 300 outcomes. The control name flips 4 pairs (0.9%) and 3 outcomes.
- Harsh minus lenient is +0.0010 in p(AGAINST), with an interval of +0.0001 to +0.0021. Adding the control name alone moves p(AGAINST) by +0.0019.
- The test is small, and it covers one place for the name, the front of the text, and not the place a name sits in a
  real decision. It also tests the heads only, not the language model layer.

Rerun with `python -m src.judge_swap`. It needs the checkpoint and a GPU, and takes about 15 minutes on an RTX 5060.
