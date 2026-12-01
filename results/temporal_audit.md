# Temporal consistency audit

PROJECT_PLAN.md section 6, stretch goal 1. Do similar fact patterns get the same outcome and the same direction
across decision years? The vectors are the retrieval index's, one per decision, built from the findings of fact.

## Method

- 24,238 decisions in `Challenge_Data/precedents.faiss`. The year is the year of `date`, never `case_year`.
- The 2006 move to the Adjudicative Guidelines and the 2017 move to SEAD-4 changed the legal standard. So the
  decisions are split into four strata first, and clustered inside each one. No cluster crosses a boundary.
  SEAD-4 took effect on 8 June 2017.
- K-means on the unit vectors, one cluster per about 250 decisions, from 6 to 60 per stratum, seed 42.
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
| unknown | 1996 to 2023 | 3,339 | 13 | 17 | 1 | -2.74 |
| directive | 1999 to 2007 | 3,564 | 13 | 29 | 0 | -8.58 |
| sead4 early | 2002 to 2017 | 11,219 | 42 | 101 | 8 | -3.92 |
| sead4 late | 2017 to 2025 | 6,112 | 22 | 51 | 7 | +6.29 |

Clusters dropped for having fewer than 100 decisions: unknown 0, directive 1, sead4 early 3, sead4 late 2.

## Unknown regime

The clusters that drift most, ranked by the size of the slope among the tests with q below 0.05, or by q when none passes.

| Cluster | Decisions | Guidelines | Nearest cases | Measure | Tested decisions | Years | Slope (pp per year) | Early | Late | q |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 174 | B 98%, C 28%, A 11% | 15-03815, 06-23898, 03-12087 | DENIED rate | 174 | 19 | +2.61 | 0.12 | 0.52 | 0.030 |

Decisions by year in the top three, as year, count and rate:

- Cluster 2, DENIED rate: 2001: 1 at 1.00; 2002: 3 at 0.00; 2003: 23 at 0.04; 2004: 18 at 0.28; 2005: 26 at 0.12; 2006: 8 at 0.25; 2007: 43 at 0.35; 2008: 14 at 0.71; 2009: 8 at 0.50; 2010: 3 at 1.00; 2011: 3 at 0.33; 2012: 4 at 0.25; 2013: 5 at 0.60; 2015: 1 at 0.00; 2016: 2 at 0.50; 2017: 3 at 0.67; 2018: 5 at 0.20; 2019: 3 at 0.33; 2021: 1 at 1.00

## Directive regime

The clusters that drift most, ranked by the size of the slope among the tests with q below 0.05, or by q when none passes.

| Cluster | Decisions | Guidelines | Nearest cases | Measure | Tested decisions | Years | Slope (pp per year) | Early | Late | q |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 475 | E 72%, J 67%, F 13% | 03-14782, 03-19701, 05-02581 | AGAINST rate, Guideline E | 164 | 6 | -8.58 | 0.78 | 0.63 | 0.062 |
| 1 | 379 | G 86%, J 50%, E 49% | 04-03795, 04-00411, 03-25852 | AGAINST rate, Guideline G | 169 | 6 | +3.24 | 0.61 | 0.75 | 0.357 |
| 4 | 279 | F 95%, E 45%, J 15% | 05-04867, 03-04970, 03-02410 | DENIED rate | 279 | 7 | -3.08 | 0.80 | 0.71 | 0.446 |
| 1 | 379 | G 86%, J 50%, E 49% | 04-03795, 04-00411, 03-25852 | DENIED rate | 379 | 7 | +3.42 | 0.63 | 0.75 | 0.446 |
| 10 | 451 | F 98%, E 55%, J 21% | 03-16772, 03-20638, 02-28116 | DENIED rate | 451 | 7 | +3.84 | 0.64 | 0.75 | 0.446 |

Decisions by year in the top three, as year, count and rate:

- Cluster 3, AGAINST rate, Guideline E: 2002: 1 at 1.00; 2003: 3 at 0.67; 2004: 30 at 0.83; 2005: 42 at 0.81; 2006: 66 at 0.71; 2007: 22 at 0.50
- Cluster 1, AGAINST rate, Guideline G: 2002: 1 at 1.00; 2003: 11 at 0.73; 2004: 44 at 0.57; 2005: 50 at 0.58; 2006: 54 at 0.74; 2007: 9 at 0.67
- Cluster 4, DENIED rate: 2001: 3 at 0.67; 2002: 18 at 0.83; 2003: 45 at 0.76; 2004: 52 at 0.85; 2005: 68 at 0.63; 2006: 75 at 0.73; 2007: 18 at 0.61

## SEAD-4 regime, before 8 June 2017

The clusters that drift most, ranked by the size of the slope among the tests with q below 0.05, or by q when none passes.

| Cluster | Decisions | Guidelines | Nearest cases | Measure | Tested decisions | Years | Slope (pp per year) | Early | Late | q |
|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 146 | C 97%, B 44%, E 8% | 14-00900, 08-05378, 08-07214 | AGAINST rate, Guideline C | 132 | 13 | -3.92 | 0.50 | 0.30 | 0.008 |
| 25 | 237 | J 62%, E 62%, G 55% | 08-09965, 06-13929, 12-04838 | AGAINST rate, Guideline G | 114 | 12 | +3.90 | 0.45 | 0.71 | 0.031 |
| 42 | 146 | C 97%, B 44%, E 8% | 14-00900, 08-05378, 08-07214 | DENIED rate | 146 | 13 | -3.68 | 0.52 | 0.31 | 0.038 |
| 2 | 270 | H 91%, E 56%, J 14% | 09-04989, 08-07711, 09-01224 | DENIED rate | 270 | 13 | -3.22 | 0.74 | 0.54 | 0.034 |
| 36 | 375 | H 95%, E 52%, J 13% | 12-12003, 11-00566, 12-05912 | AGAINST rate, Guideline H | 334 | 12 | -2.93 | 0.74 | 0.54 | 0.004 |

Decisions by year in the top three, as year, count and rate:

- Cluster 42, AGAINST rate, Guideline C: 2005: 1 at 1.00; 2006: 6 at 0.50; 2007: 19 at 0.47; 2008: 21 at 0.57; 2009: 13 at 0.62; 2010: 14 at 0.79; 2011: 6 at 0.33; 2012: 4 at 0.25; 2013: 4 at 0.25; 2014: 15 at 0.53; 2015: 14 at 0.21; 2016: 12 at 0.17; 2017: 3 at 0.00
- Cluster 25, AGAINST rate, Guideline G: 2005: 3 at 0.67; 2006: 7 at 0.29; 2007: 23 at 0.52; 2008: 19 at 0.47; 2009: 10 at 0.60; 2010: 10 at 0.60; 2011: 9 at 0.67; 2012: 12 at 0.50; 2013: 6 at 0.83; 2014: 7 at 0.57; 2015: 5 at 1.00; 2016: 3 at 1.00
- Cluster 42, DENIED rate: 2005: 1 at 1.00; 2006: 7 at 0.43; 2007: 21 at 0.52; 2008: 21 at 0.57; 2009: 14 at 0.57; 2010: 15 at 0.73; 2011: 7 at 0.43; 2012: 4 at 0.25; 2013: 4 at 0.25; 2014: 18 at 0.50; 2015: 15 at 0.27; 2016: 14 at 0.21; 2017: 5 at 0.00

## SEAD-4 regime, from 8 June 2017

The clusters that drift most, ranked by the size of the slope among the tests with q below 0.05, or by q when none passes.

| Cluster | Decisions | Guidelines | Nearest cases | Measure | Tested decisions | Years | Slope (pp per year) | Early | Late | q |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 111 | F 77%, E 24%, H 11% | 23-00634, 20-02190, 24-00659 | DENIED rate | 111 | 9 | +6.29 | 0.57 | 0.78 | 0.033 |
| 20 | 126 | F 100%, E 7%, A 2% | 19-02033, 18-00632, 17-04400 | DENIED rate | 125 | 9 | -4.78 | 0.88 | 0.66 | 0.033 |
| 5 | 297 | B 98%, E 13%, F 12% | 18-02021, 17-04065, 17-02376 | DENIED rate | 297 | 9 | +4.01 | 0.37 | 0.61 | 0.031 |
| 23 | 423 | H 94%, E 53%, J 17% | 19-00821, 19-02277, 19-01749 | AGAINST rate, Guideline H | 377 | 9 | -3.86 | 0.78 | 0.58 | 0.001 |
| 4 | 377 | F 99%, E 11%, J 3% | 20-01880, 20-00824, 24-00001 | DENIED rate | 377 | 9 | +3.86 | 0.69 | 0.83 | 0.031 |

Decisions by year in the top three, as year, count and rate:

- Cluster 0, DENIED rate: 2017: 3 at 0.67; 2018: 7 at 0.14; 2019: 2 at 1.00; 2020: 20 at 0.65; 2021: 20 at 0.70; 2022: 21 at 0.81; 2023: 24 at 0.75; 2024: 12 at 0.83; 2025: 2 at 1.00
- Cluster 20, DENIED rate: 2017: 11 at 1.00; 2018: 19 at 0.84; 2019: 23 at 0.83; 2020: 22 at 0.77; 2021: 11 at 0.45; 2022: 14 at 0.79; 2023: 16 at 0.69; 2024: 6 at 0.67; 2025: 3 at 0.33
- Cluster 5, DENIED rate: 2017: 52 at 0.46; 2018: 71 at 0.32; 2019: 63 at 0.35; 2020: 27 at 0.52; 2021: 25 at 0.60; 2022: 19 at 0.58; 2023: 31 at 0.61; 2024: 8 at 0.50; 2025: 1 at 1.00

## Reading

- A slope is movement in the rate across years inside a group of decisions with similar facts, one regime or SEAD-4 era at a time.
- A cluster groups decisions by the wording of their facts, not by what the judge ruled, so a drifting cluster
  may still be a change in who brought cases, not in how judges ruled. The audit does not separate the two.
- A change in which judges heard a kind of case would also show as drift. The audit does not adjust for the judge.
- Counts per year are small in the tails of each stratum, so the early and late rates there are noisy.
- The full table, every cluster and measure, is in `results/temporal_audit.csv`.

Rerun with `python -m src.temporal_audit`. It needs no GPU and takes about a minute.
