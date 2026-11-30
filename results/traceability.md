# Traceability pass rate

The pass rate is the share of answered findings where the reviewer said the cited span supports its condition, yes / (yes + no), with a 95% Wilson interval, and unsure or blank rows count in neither.

Source is the channel, rule for the extractor and llm for the language model, and all means both. Regime all means every regime.

| Source | Regime | Findings | Yes | No | Unsure | Blank | Pass rate | 95% interval |
|---|---|---|---|---|---|---|---|---|
| all | all | 100 | 78 | 22 | 0 | 0 | 78.0% | 68.9% to 85.0% |
| all | directive | 10 | 8 | 2 | 0 | 0 | 80.0% | 49.0% to 94.3% |
| all | sead4 | 74 | 54 | 20 | 0 | 0 | 73.0% | 61.9% to 81.8% |
| all | unknown | 16 | 16 | 0 | 0 | 0 | 100.0% | 80.6% to 100.0% |
| rule | all | 50 | 34 | 16 | 0 | 0 | 68.0% | 54.2% to 79.2% |
| llm | all | 50 | 44 | 6 | 0 | 0 | 88.0% | 76.2% to 94.4% |
| rule | directive | 5 | 4 | 1 | 0 | 0 | 80.0% | 37.6% to 96.4% |
| rule | sead4 | 40 | 25 | 15 | 0 | 0 | 62.5% | 47.0% to 75.8% |
| rule | unknown | 5 | 5 | 0 | 0 | 0 | 100.0% | 56.6% to 100.0% |
| llm | directive | 5 | 4 | 1 | 0 | 0 | 80.0% | 37.6% to 96.4% |
| llm | sead4 | 34 | 29 | 5 | 0 | 0 | 85.3% | 69.9% to 93.6% |
| llm | unknown | 11 | 11 | 0 | 0 | 0 | 100.0% | 74.1% to 100.0% |

## Findings answered no or unsure

| Finding | Case number | Code | Channel | Answer | Reviewer's note |
|---|---|---|---|---|---|
| 2 | 01-22402 | AG ¶ 19(f) | llm | no | about seizure of tax refunds for child support arrearage, not failure to file or pay income taxes |
| 6 | 17-01528 | AG ¶ 19(e) | rule | no | only recites the guideline rules without applying them to the applicant |
| 8 | 11-00257 | AG ¶ 20(e) | rule | no | only recites all six mitigating conditions under AG ¶ 20 without applying (e) to the applicant |
| 14 | 09-04092 | AG ¶ 20(f) | rule | no | only recites the six mitigating conditions in the guideline without applying them to the applicant |
| 15 | 14-06921 | AG ¶ 19(h) | rule | no | quote is about unexplained affluence (old AG ¶ 19(h)), not gambling |
| 16 | 14-02925 | AG ¶ 19(g) | rule | no | points to a different condition: old AG ¶ 19(g) (failure to file income tax returns), not unexplained affluence |
| 19 | 17-01177 | AG ¶ 19(e) | rule | no | only recites the guideline rules without applying them to the applicant |
| 28 | 16-01892 | AG ¶ 19(i) | rule | no | judge only applied (a), (c), and (f); (i) is only recited in the full guideline list and never applied |
| 30 | 16-00727 | AG ¶ 20(f) | rule | no | only recites all seven mitigating conditions in AG ¶ 20 without applying (f) to the applicant |
| 32 | 15-03687 | AG ¶ 19(g) | rule | no | points to a different condition: old AG ¶ 19(g) (failure to file income tax returns), not unexplained affluence |
| 37 | 11-11578 | AG ¶ 19(d) | llm | no | about applicant's second wife forging checks as a circumstance beyond his control under AG ¶ 20(b), not deceptive/illegal financial practices by the applicant under AG ¶ 19(d) |
| 44 | 15-06461 | AG ¶ 20(b) | rule | no | only recites the text of AG ¶ 20(b) as an example of a mitigating condition without applying it to the applicant in this passage |
| 47 | 03-04970 | AG ¶ 19(d) | rule | no | judge mistyped E2.A6.1.2.2 for history of not meeting financial obligations (AG ¶ 19(c)), not deceptive or illegal financial practices |
| 49 | 16-02939 | AG ¶ 19(i) | rule | no | judge only applied (a) and (c); (i) is only recited in the full guideline list and never applied |
| 51 | 16-01892 | AG ¶ 19(h) | rule | no | judge only applied (a), (c), and (f); (h) is only recited in the full guideline list and never applied |
| 52 | 15-07140 | AG ¶ 20(f) | rule | no | only recites all seven mitigating conditions in AG ¶ 20 without applying (f) to the applicant |
| 55 | 18-00685 | AG ¶ 19(g) | rule | no | points to a different condition: old AG ¶ 19(g) (failure to file income tax returns), not unexplained affluence |
| 67 | 17-02017 | AG ¶ 19(e) | llm | no | about ignoring past-due debts caused by unemployment/underemployment, not spending beyond means or frivolous/irresponsible spending |
| 72 | 11-03217 | AG ¶ 19(g) | llm | no | about not spending extravagantly / motivation for debt, not unexplained affluence inconsistent with known legal sources of income |
| 74 | 15-01908 | AG ¶ 20(d) | llm | no | points to a different condition: judge uses this for responsible conduct under AG ¶ 20(b), not AG ¶ 20(d) |
| 77 | 17-01528 | AG ¶ 19(i) | rule | no | only recites the full AG ¶ 19 list without applying (i) to the applicant; judge only applied (a) and (c) |
| 93 | 09-03521 | AG ¶ 19(f) | llm | no | about failing to pay county property taxes, not Federal, state, or local income taxes |
