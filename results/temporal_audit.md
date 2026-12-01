# Temporal consistency audit

PROJECT_PLAN.md section 6, stretch goal 1. Do similar fact patterns get the same outcome and the same direction
across decision years? The vectors are the retrieval index's, one per decision, built from the findings of fact.

## Method

- 24,238 decisions in `Challenge_Data/precedents.faiss`. The year is the year of `date`, never `case_year`.
- The 2006 move to the Adjudicative Guidelines and the 2017 move to SEAD-4 changed the legal standard. So the
  decisions are split into four strata first, and clustered inside each one. No cluster crosses a boundary.
  SEAD-4 took effect on 8 June 2017.
- Spherical k-means with faiss, one cluster per about 250 decisions, from 6 to 60 per stratum, seed 42.
  A cluster with fewer than 100 decisions is dropped.
- DENIED rate uses decisions with a DENIED or GRANTED outcome. AGAINST rate uses decisions with a judge-ruled label
  and a FOR or AGAINST ruling on the guideline, and needs at least 80 of them in the cluster.
- The test per cluster is the slope of the 0 or 1 outcome on the year, in percentage points per year, over at least 6
  distinct years. P values are corrected with Benjamini and Hochberg within one stratum and one measure.
  The test treats decisions as independent, so q is a screen for where to look and not proof of drift.
- Early and late are the rates among the earliest and the latest third of a cluster's decisions by year.

## Summary

| Stratum | Years | Decisions | Clusters | Tests | Tests with q below 0.05 | Largest slope of any test (pp per year) |
|---|---|---|---|---|---|---|
| unknown | 1996 to 2023 | 3,339 | 12 | 16 | 1 | +2.38 |
| directive | 1999 to 2007 | 3,564 | 14 | 28 | 0 | -7.99 |
| sead4 early | 2002 to 2017 | 11,219 | 44 | 103 | 7 | +3.87 |
| sead4 late | 2017 to 2025 | 6,112 | 23 | 52 | 5 | +6.75 |

Clusters dropped for having fewer than 100 decisions: unknown 1, directive 0, sead4 early 1, sead4 late 1.

## Unknown regime

The clusters that drift most, ranked by the size of the slope among the tests with q below 0.05, or by q when none passes.

| Cluster | Decisions | Guidelines | Nearest cases | Measure | Tested decisions | Years | Slope (pp per year) | Early | Late | q |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 222 | B 99%, C 27%, A 9% | 03-22855, 15-03815, 00-0758 | DENIED rate | 222 | 19 | +2.38 | 0.20 | 0.47 | 0.027 |

Decisions by year in the top three, as year, count and rate:

- Cluster 10, DENIED rate: 2001: 2 at 1.00; 2002: 5 at 0.00; 2003: 40 at 0.07; 2004: 34 at 0.35; 2005: 37 at 0.11; 2006: 12 at 0.17; 2007: 43 at 0.37; 2008: 12 at 0.67; 2009: 8 at 0.50; 2010: 3 at 1.00; 2011: 3 at 0.33; 2012: 4 at 0.25; 2013: 4 at 0.50; 2015: 1 at 0.00; 2016: 2 at 0.50; 2017: 3 at 0.67; 2018: 5 at 0.20; 2019: 3 at 0.33; 2021: 1 at 1.00

## Directive regime

The clusters that drift most, ranked by the size of the slope among the tests with q below 0.05, or by q when none passes.

| Cluster | Decisions | Guidelines | Nearest cases | Measure | Tested decisions | Years | Slope (pp per year) | Early | Late | q |
|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 462 | E 70%, J 63%, F 14% | 03-14782, 03-19701, 05-02581 | AGAINST rate, Guideline E | 161 | 6 | -7.99 | 0.81 | 0.66 | 0.067 |
| 10 | 153 | B 82%, C 65%, E 13% | 05-01707, 02-09944, 01-10189 | DENIED rate | 153 | 8 | +6.35 | 0.29 | 0.57 | 0.084 |
| 13 | 183 | B 96%, C 24%, E 14% | 04-02257, 05-01583, 05-01141 | AGAINST rate, Guideline B | 113 | 6 | +5.97 | 0.38 | 0.54 | 0.219 |
| 6 | 119 | B 91%, C 77%, E 18% | 01-02452, 02-28320, 03-18806 | DENIED rate | 119 | 7 | -7.18 | 0.59 | 0.49 | 0.221 |
| 4 | 298 | F 95%, E 51%, J 19% | 03-17774, 04-05085, 04-06360 | AGAINST rate, Guideline F | 143 | 6 | -6.20 | 0.72 | 0.64 | 0.255 |

Decisions by year in the top three, as year, count and rate:

- Cluster 8, AGAINST rate, Guideline E: 2002: 1 at 1.00; 2003: 5 at 0.80; 2004: 33 at 0.85; 2005: 42 at 0.79; 2006: 61 at 0.72; 2007: 19 at 0.53
- Cluster 10, DENIED rate: 2000: 1 at 0.00; 2001: 9 at 0.22; 2002: 32 at 0.28; 2003: 30 at 0.47; 2004: 17 at 0.53; 2005: 23 at 0.48; 2006: 37 at 0.62; 2007: 4 at 0.25
- Cluster 13, AGAINST rate, Guideline B: 2002: 1 at 1.00; 2003: 22 at 0.32; 2004: 32 at 0.31; 2005: 26 at 0.35; 2006: 23 at 0.70; 2007: 9 at 0.33

## SEAD-4 regime, before 8 June 2017

The clusters that drift most, ranked by the size of the slope among the tests with q below 0.05, or by q when none passes.

| Cluster | Decisions | Guidelines | Nearest cases | Measure | Tested decisions | Years | Slope (pp per year) | Early | Late | q |
|---|---|---|---|---|---|---|---|---|---|---|
| 5 | 347 | B 72%, C 69%, E 13% | 10-00660, 11-14339, 11-10187 | AGAINST rate, Guideline C | 212 | 13 | -3.09 | 0.43 | 0.26 | 0.006 |
| 2 | 289 | H 91%, E 56%, J 15% | 08-07711, 09-04989, 14-04740 | DENIED rate | 289 | 13 | -2.83 | 0.74 | 0.56 | 0.033 |
| 26 | 349 | F 100%, E 16%, A 4% | 11-09502, 09-08350, 11-08739 | DENIED rate | 348 | 13 | -2.77 | 0.68 | 0.51 | 0.021 |
| 5 | 347 | B 72%, C 69%, E 13% | 10-00660, 11-14339, 11-10187 | DENIED rate | 347 | 13 | -2.61 | 0.46 | 0.30 | 0.021 |
| 39 | 397 | H 96%, E 51%, J 13% | 12-12003, 11-00566, 12-05912 | AGAINST rate, Guideline H | 355 | 12 | -2.56 | 0.72 | 0.55 | 0.011 |

Decisions by year in the top three, as year, count and rate:

- Cluster 5, AGAINST rate, Guideline C: 2005: 1 at 1.00; 2006: 6 at 0.50; 2007: 29 at 0.34; 2008: 31 at 0.45; 2009: 23 at 0.52; 2010: 22 at 0.68; 2011: 9 at 0.44; 2012: 11 at 0.27; 2013: 7 at 0.29; 2014: 24 at 0.54; 2015: 23 at 0.13; 2016: 20 at 0.15; 2017: 6 at 0.00
- Cluster 2, DENIED rate: 2005: 2 at 1.00; 2006: 15 at 0.73; 2007: 38 at 0.82; 2008: 24 at 0.67; 2009: 37 at 0.68; 2010: 36 at 0.81; 2011: 33 at 0.64; 2012: 22 at 0.68; 2013: 21 at 0.43; 2014: 21 at 0.62; 2015: 25 at 0.56; 2016: 9 at 0.67; 2017: 6 at 0.33
- Cluster 26, DENIED rate: 2005: 2 at 0.50; 2006: 13 at 0.92; 2007: 46 at 0.67; 2008: 37 at 0.65; 2009: 33 at 0.67; 2010: 20 at 0.65; 2011: 19 at 0.63; 2012: 21 at 0.43; 2013: 40 at 0.45; 2014: 45 at 0.47; 2015: 54 at 0.54; 2016: 13 at 0.46; 2017: 5 at 0.60

## SEAD-4 regime, from 8 June 2017

The clusters that drift most, ranked by the size of the slope among the tests with q below 0.05, or by q when none passes.

| Cluster | Decisions | Guidelines | Nearest cases | Measure | Tested decisions | Years | Slope (pp per year) | Early | Late | q |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 169 | E 82%, J 71%, F 31% | 19-01632, 22-00010, 19-02677 | AGAINST rate, Guideline J | 116 | 9 | +6.75 | 0.42 | 0.74 | 0.004 |
| 0 | 169 | E 82%, J 71%, F 31% | 19-01632, 22-00010, 19-02677 | AGAINST rate, Guideline E | 132 | 9 | +4.76 | 0.52 | 0.77 | 0.050 |
| 7 | 423 | H 94%, E 51%, J 17% | 19-00821, 19-02277, 19-01749 | AGAINST rate, Guideline E | 201 | 9 | -3.67 | 0.81 | 0.63 | 0.050 |
| 7 | 423 | H 94%, E 51%, J 17% | 19-00821, 19-02277, 19-01749 | AGAINST rate, Guideline H | 377 | 9 | -3.50 | 0.77 | 0.59 | 0.003 |
| 8 | 471 | B 97%, E 14%, F 11% | 18-02021, 17-02376, 17-04065 | AGAINST rate, Guideline B | 442 | 9 | +2.18 | 0.33 | 0.50 | 0.046 |

Decisions by year in the top three, as year, count and rate:

- Cluster 0, AGAINST rate, Guideline J: 2017: 5 at 0.60; 2018: 12 at 0.25; 2019: 12 at 0.33; 2020: 10 at 0.70; 2021: 15 at 0.73; 2022: 33 at 0.70; 2023: 16 at 0.75; 2024: 10 at 0.80; 2025: 3 at 0.67
- Cluster 0, AGAINST rate, Guideline E: 2017: 8 at 0.62; 2018: 13 at 0.31; 2019: 16 at 0.56; 2020: 13 at 0.69; 2021: 17 at 0.59; 2022: 33 at 0.76; 2023: 18 at 0.78; 2024: 11 at 0.73; 2025: 3 at 0.67
- Cluster 7, AGAINST rate, Guideline E: 2017: 18 at 0.72; 2018: 31 at 0.84; 2019: 26 at 0.85; 2020: 11 at 0.82; 2021: 20 at 0.70; 2022: 35 at 0.63; 2023: 42 at 0.57; 2024: 14 at 0.71; 2025: 4 at 0.50

## Reading

- A slope is movement in the rate across years inside a group of decisions with similar facts, one regime or SEAD-4 era at a time.
- A cluster groups decisions by the wording of their facts, not by what the judge ruled, so a drifting cluster
  may still be a change in who brought cases, not in how judges ruled. The audit does not separate the two.
- A change in which judges heard a kind of case would also show as drift. The audit does not adjust for the judge.
- Counts per year are small in the tails of each stratum, so the early and late rates there are noisy.
- The full table, every cluster and measure, is in `results/temporal_audit.csv`.

Rerun with `python -m src.temporal_audit`. It needs no GPU and takes about a minute.
