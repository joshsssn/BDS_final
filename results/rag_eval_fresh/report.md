# Assistant evaluation on the 20-question test set

Generated 2026-12-10T19:55:38+00:00 by `python -m eval.run_eval`.
Protocol: `eval/README.md`. Questions and expected answers: `eval/questions.jsonl`.

## Summary

| Scope | Questions | Correct answers | Correct citations | Correct refusals | Latency p50 / p95 (s) |
|---|---|---|---|---|---|
| all | 10 | 9/10 (90 %) | 6/7 (86 %) | 9/10 (90 %) | 17.23 / 30.92 |
| graph | 4 | 3/4 (75 %) | 3/4 (75 %) | 3/4 (75 %) | 17.3 / 19.17 |
| documents | 3 | 3/3 (100 %) | 3/3 (100 %) | 3/3 (100 %) | 18.39 / 21.81 |
| no_answer | 3 | 3/3 (100 %) | n/a | 3/3 (100 %) | 10.37 / 35.29 |

Errors (no response): 0.

## Per question

| Id | Category | Route | Refused | Answer | Citations | Refusal | Latency (s) | Missing |
|---|---|---|---|---|---|---|---|---|
| FG01 | graph | graph | no | yes | yes | yes | 19.3 |  |
| FG02 | graph | none | yes | **no** | **no** | **no** | 12.1 | fact `Premier League`; fact `num:2909390000`; cite `Competition:GB1` |
| FG03 | graph | graph | no | yes | yes | yes | 16.1 |  |
| FG04 | graph | graph | no | yes | yes | yes | 18.6 |  |
| FD01 | documents | documents | no | yes | yes | yes | 22.2 |  |
| FD02 | documents | documents | no | yes | yes | yes | 18.4 |  |
| FD03 | documents | documents | no | yes | yes | yes | 7.8 |  |
| FN01 | no_answer | none | yes | yes | n/a | yes | 0.0 |  |
| FN02 | no_answer | none | yes | yes | n/a | yes | 10.4 |  |
| FN03 | no_answer | none | yes | yes | n/a | yes | 38.1 |  |

## Failures in detail

### FG02 (graph): Which of the seven leagues spent the most on transfer fees in the 2023-24 season, and how much?

- Expected: The Premier League: about €2.91bn over 366 incoming transfers with a known fee, far ahead of Ligue 1 (€1.15bn), Serie A (€1.05bn) and the Bundesliga (€0.85bn); the Eredivisie spent the least (€0.24bn).
- Got: The provided Graph data is limited to the 2015/16 season, and the Documents do not contain transfer statistics for the 2023-24 season.
- Missing facts: Premier League, num:2909390000
- Missing citations: Competition:GB1
