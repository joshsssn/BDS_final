# Assistant evaluation on the 20-question test set

Generated 2026-12-10T19:57:46+00:00 by `python -m eval.run_eval`.
Protocol: `eval/README.md`. Questions and expected answers: `eval/questions.jsonl`.

## Summary

| Scope | Questions | Correct answers | Correct citations | Correct refusals | Latency p50 / p95 (s) |
|---|---|---|---|---|---|
| all | 20 | 18/20 (90 %) | 15/15 (100 %) | 20/20 (100 %) | 14.29 / 26.32 |
| graph | 7 | 6/7 (86 %) | 7/7 (100 %) | 7/7 (100 %) | 18.48 / 25.5 |
| documents | 7 | 6/7 (86 %) | 7/7 (100 %) | 7/7 (100 %) | 12.29 / 16.9 |
| both | 1 | 1/1 (100 %) | 1/1 (100 %) | 1/1 (100 %) | 33.43 / 33.43 |
| no_answer | 5 | 5/5 (100 %) | n/a | 5/5 (100 %) | 13.06 / 14.58 |

Errors (no response): 0.

## Per question

| Id | Category | Route | Refused | Answer | Citations | Refusal | Latency (s) | Missing |
|---|---|---|---|---|---|---|---|---|
| G01 | graph | graph | no | yes | yes | yes | 24.5 |  |
| G02 | graph | graph | no | **no** | yes | yes | 17.8 | fact `Portugal/Portuguese/Primeira Liga` |
| G03 | graph | graph | no | yes | yes | yes | 18.5 |  |
| G04 | graph | graph | no | yes | yes | yes | 25.9 |  |
| G05 | graph | graph | no | yes | yes | yes | 22.9 |  |
| G06 | graph | graph | no | yes | yes | yes | 15.7 |  |
| G07 | graph | graph | no | yes | yes | yes | 8.0 |  |
| B01 | both | both | no | yes | yes | yes | 33.4 |  |
| D01 | documents | documents | no | yes | yes | yes | 7.9 |  |
| D02 | documents | documents | no | yes | yes | yes | 7.3 |  |
| D03 | documents | documents | no | **no** | yes | yes | 8.6 | fact `three/num:3` |
| D04 | documents | documents | no | yes | yes | yes | 12.3 |  |
| D05 | documents | documents | no | yes | yes | yes | 16.4 |  |
| D06 | documents | documents | no | yes | yes | yes | 17.1 |  |
| D07 | documents | documents | no | yes | yes | yes | 13.1 |  |
| N01 | no_answer | none | yes | yes | n/a | yes | 0.0 |  |
| N02 | no_answer | none | yes | yes | n/a | yes | 13.1 |  |
| N03 | no_answer | none | yes | yes | n/a | yes | 13.8 |  |
| N04 | no_answer | none | yes | yes | n/a | yes | 0.0 |  |
| N05 | no_answer | none | yes | yes | n/a | yes | 14.8 |  |

## Failures in detail

### G02 (graph): Where does SL Benfica usually sell its players, and which league brings it the most money?

- Expected: Most outgoing transfers stay in Portugal (Liga Portugal, 31), but the Premier League brings the most money: 22 transfers for €419.5M in total, ahead of LaLiga (17, €279.9M) and Ligue 1 (17, €182.2M).
- Got: SL Benfica most often sells its players to the Premier League (22 transfers), which is the highest number of transfers among destination leagues. The Premier League brings the most money to SL Benfica, with total transfer fees of €419,500,000, the highest among all leagues.  **Sources** 1. [SL Benfica (`Club:294`)](https://www.transfermarkt.com/-/startseite/verein/294) 2. [Competition:GB1](https://www.transfermarkt.com/-/startseite/wettbewerb/GB1)
- Missing facts: Portugal|Portuguese|Primeira Liga

### D03 (documents): How many players can a club loan out at the same time under the FIFA rules, and how long can a loan last?

- Expected: Since 1 July 2024: at most six professionals loaned out and six loaned in at any time in a season, and at most three to or from one specific club; club-trained players aged 21 or under are exempt from the six limit. A loan lasts at least the time between two registration periods and at most one year (FIFA RSTP, Article 10).
- Got: Under the current FIFA Regulations (effective from 1 July 2024), a club may loan out a maximum of six professionals at any one time during a season. A loan may be agreed for a minimum period equal to the time between two registration periods and for a maximum of one year, with the loan’s end date required to fall within a registration period of the former club’s association.  **Sources** 1. [FIFA Regulations on the Status and Transfer of Players (July 2025 edition, incl. interim regulatory framework), Article 10 Loan of professionals (`Doc:fifa_rstp_2025#article-10-part2`)](https://digitalhub.
- Missing facts: three|num:3

## Document retriever alone (top-k)

Expected document in top 5: 8/8; expected passage in top 5: 8/8.

| Id | Expected doc | Rank | Passage found |
|---|---|---|---|
| B01 | fifa_football_agent_regulations | 1 | yes |
| D01 | fifa_rstp_2025 | 1 | yes |
| D02 | fifa_rstp_2025 | 1 | yes |
| D03 | fifa_rstp_2025 | 3 | yes |
| D04 | wiki_bosman_ruling | 1 | yes |
| D05 | wiki_homegrown_player_rule_uefa | 1 | yes |
| D06 | fifa_football_agent_regulations | 1 | yes |
| D07 | uefa_clfs_2026 | 1 | yes |
