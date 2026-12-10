# Assistant evaluation on the 20-question test set

Generated 2026-12-10T19:00:22+00:00 by `python -m eval.run_eval` (DRY RUN, fake assistant).
Protocol: `eval/README.md`. Questions and expected answers: `eval/questions.jsonl`.

## Summary

| Scope | Questions | Correct answers | Correct citations | Correct refusals | Latency p50 / p95 (s) |
|---|---|---|---|---|---|
| all | 20 | 19/20 (95 %) | 14/15 (93 %) | 20/20 (100 %) | 1.78 / 2.24 |
| graph | 7 | 6/7 (86 %) | 7/7 (100 %) | 7/7 (100 %) | 1.75 / 2.14 |
| documents | 7 | 7/7 (100 %) | 6/7 (86 %) | 7/7 (100 %) | 2.12 / 2.5 |
| both | 1 | 1/1 (100 %) | 1/1 (100 %) | 1/1 (100 %) | 1.82 / 1.82 |
| no_answer | 5 | 5/5 (100 %) | n/a | 5/5 (100 %) | 0.4 / 0.4 |

Errors (no response): 0.

## Per question

| Id | Category | Route | Refused | Answer | Citations | Refusal | Latency (s) | Missing |
|---|---|---|---|---|---|---|---|---|
| G01 | graph | graph | no | yes | yes | yes | 2.2 |  |
| G02 | graph | graph | no | yes | yes | yes | 2.0 |  |
| G03 | graph | graph | no | **no** | yes | yes | 1.3 | fact `Achraf Hakimi/Hakimi/Donnarumma` |
| G04 | graph | graph | no | yes | yes | yes | 1.8 |  |
| G05 | graph | graph | no | yes | yes | yes | 1.6 |  |
| G06 | graph | graph | no | yes | yes | yes | 1.7 |  |
| G07 | graph | graph | no | yes | yes | yes | 1.7 |  |
| B01 | both | both | no | yes | yes | yes | 1.8 |  |
| D01 | documents | documents | no | yes | yes | yes | 2.2 |  |
| D02 | documents | documents | no | yes | **no** | yes | 1.8 | cite `Doc:fifa_rstp_2025` |
| D03 | documents | documents | no | yes | yes | yes | 2.6 |  |
| D04 | documents | documents | no | yes | yes | yes | 2.1 |  |
| D05 | documents | documents | no | yes | yes | yes | 2.2 |  |
| D06 | documents | documents | no | yes | yes | yes | 2.1 |  |
| D07 | documents | documents | no | yes | yes | yes | 2.0 |  |
| N01 | no_answer | none | yes | yes | n/a | yes | 0.4 |  |
| N02 | no_answer | none | yes | yes | n/a | yes | 0.4 |  |
| N03 | no_answer | none | yes | yes | n/a | yes | 0.4 |  |
| N04 | no_answer | none | yes | yes | n/a | yes | 0.4 |  |
| N05 | no_answer | none | yes | yes | n/a | yes | 0.4 |  |

## Failures in detail

### G03 (graph): Through which teammates is Lionel Messi connected to Erling Haaland?

- Expected: Two hops: Messi played with Achraf Hakimi (or Gianluigi Donnarumma) at PSG, who played with Haaland (Hakimi at Dortmund, Donnarumma at Manchester City).
- Got: Messi and Haaland are connected through Kylian Mbappé.
- Missing facts: Achraf Hakimi|Hakimi|Donnarumma

### D02 (documents): How long can the two annual registration periods (transfer windows) last under FIFA rules?

- Expected: The first period: between 8 and 12 weeks; the second, mid-season: between 4 and 8 weeks; together at most 16 weeks (FIFA RSTP, Article 6 paragraph 2).
- Got: The first period: between 8 and 12 weeks; the second, mid-season: between 4 and 8 weeks; together at most 16 weeks (FIFA RSTP, Article 6 paragraph 2).
- Missing citations: Doc:fifa_rstp_2025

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
