# Assistant evaluation on the 20-question test set

Generated 2026-12-10T19:51:38+00:00 by `python -m eval.run_eval`.
Protocol: `eval/README.md`. Questions and expected answers: `eval/questions.jsonl`.

## Summary

| Scope | Questions | Correct answers | Correct citations | Correct refusals | Latency p50 / p95 (s) |
|---|---|---|---|---|---|
| all | 20 | 15/20 (75 %) | 13/15 (87 %) | 17/20 (85 %) | 12.19 / 31.47 |
| graph | 7 | 7/7 (100 %) | 7/7 (100 %) | 7/7 (100 %) | 20.73 / 31.17 |
| documents | 7 | 3/7 (43 %) | 5/7 (71 %) | 5/7 (71 %) | 12.15 / 17.27 |
| both | 1 | 1/1 (100 %) | 1/1 (100 %) | 1/1 (100 %) | 32.88 / 32.88 |
| no_answer | 5 | 4/5 (80 %) | n/a | 4/5 (80 %) | 6.21 / 25.5 |

Errors (no response): 2.

## Per question

| Id | Category | Route | Refused | Answer | Citations | Refusal | Latency (s) | Missing |
|---|---|---|---|---|---|---|---|---|
| G01 | graph | graph | no | yes | yes | yes | 30.6 |  |
| G02 | graph | graph | no | yes | yes | yes | 20.7 |  |
| G03 | graph | graph | no | yes | yes | yes | 6.2 |  |
| G04 | graph | graph | no | yes | yes | yes | 27.0 |  |
| G05 | graph | graph | no | yes | yes | yes | 12.2 |  |
| G06 | graph | graph | no | yes | yes | yes | 31.4 |  |
| G07 | graph | graph | no | yes | yes | yes | 11.7 |  |
| B01 | both | both | no | yes | yes | yes | 32.9 |  |
| D01 | documents |  | no | **no** | **no** | **no** | 12.1 | error: ValidationError: 3 validation errors for AgentDraft
claims.0.text
  Field required [type=missing, input_value={'claim': 'A player may b...a_rstp_2025#article-5']}, input_type=dict]
    For further information visit https://errors.pydantic.dev/2.14/v/missing
claims.1.text
  Field required [type=missing, input_value={'claim': 'During that pe...a_rstp_2025#article-5']}, input_type=dict]
    For further information visit https://errors.pydantic.dev/2.14/v/missing
claims.2.text
  Field required [type=missing, input_value={'claim': 'An exception a...a_rstp_2025#article-5']}, input_type=dict]
    For further information visit https://errors.pydantic.dev/2.14/v/missing |
| D02 | documents | documents | no | yes | yes | yes | 12.2 |  |
| D03 | documents | documents | no | **no** | yes | yes | 9.1 | fact `three/num:3` |
| D04 | documents | documents | no | **no** | yes | yes | 11.4 | fact `1995` |
| D05 | documents |  | no | **no** | **no** | **no** | 15.0 | error: ValidationError: 7 validation errors for AgentDraft
claims.0.text
  Field required [type=missing, input_value={'nature': 'verified', 'e... the 2008‑09 season.'}, input_type=dict]
    For further information visit https://errors.pydantic.dev/2.14/v/missing
claims.1.text
  Field required [type=missing, input_value={'nature': 'verified', 'e...maximum of 25 players.'}, input_type=dict]
    For further information visit https://errors.pydantic.dev/2.14/v/missing
claims.2.text
  Field required [type=missing, input_value={'nature': 'verified', 'e...eir List\u202fA squad.'}, input_type=dict]
    For further information visit https://errors.pydantic.dev/2.14/v/missing
claims.3.text
  Field required [type=missing, input_value={'nature': 'verified', 'e...’s own youth system.'}, input_type=dict]
    For further information visit https://errors.pydantic.dev/2.14/v/missing
claims.4.text
  Field required [type=missing, input_value={'nature': 'verified', 'e...in a UEFA squad at 17.'}, input_type=dict]
    For further information visit https://errors.pydantic.dev/2.14/v/missing
claims.5.text
  Field required [type=missing, input_value={'nature': 'verified', 'e...etween ages 15 and 21.'}, input_type=dict]
    For further information visit https://errors.pydantic.dev/2.14/v/missing
claims.6.text
  Field required [type=missing, input_value={'nature': 'verified', 'e...in two league systems.'}, input_type=dict]
    For further information visit https://errors.pydantic.dev/2.14/v/missing |
| D06 | documents | documents | no | yes | yes | yes | 18.3 |  |
| D07 | documents | documents | no | yes | yes | yes | 13.0 |  |
| N01 | no_answer | none | yes | yes | n/a | yes | 0.0 |  |
| N02 | no_answer | none | yes | yes | n/a | yes | 8.7 |  |
| N03 | no_answer | graph | no | **no** | n/a | **no** | 29.7 |  |
| N04 | no_answer | none | yes | yes | n/a | yes | 0.0 |  |
| N05 | no_answer | none | yes | yes | n/a | yes | 6.2 |  |

## Failures in detail

### D01 (documents): Can a player be registered with three clubs in one season?

- Expected: Yes: a player may be registered with at most three clubs during one season, but is only eligible to play official matches for two of them (FIFA RSTP, Article 5 paragraph 4), with an exception for clubs in associations with overlapping seasons.
- Got: 
- Missing facts: three, two, official matches|official match
- Missing citations: Doc:fifa_rstp_2025

### D03 (documents): How many players can a club loan out at the same time under the FIFA rules, and how long can a loan last?

- Expected: Since 1 July 2024: at most six professionals loaned out and six loaned in at any time in a season, and at most three to or from one specific club; club-trained players aged 21 or under are exempt from the six limit. A loan lasts at least the time between two registration periods and at most one year (FIFA RSTP, Article 10).
- Got: A club may loan out a maximum of six players at any given time, and a loan can last from the minimum period between two registration windows up to a maximum of one year.  **Sources** 1. [FIFA Regulations on the Status and Transfer of Players (July 2025 edition, incl. interim regulatory framework), Article 10 Loan of professionals (`Doc:fifa_rstp_2025#article-10-part2`)](https://digitalhub.fifa.com/m/4139b312ba9cfb4f/original/Regulations-on-the-Status-and-Transfer-of-Players-July-2025-edition.pdf) 2. [FIFA Regulations on the Status and Transfer of Players (July 2025 edition, incl. interim regul
- Missing facts: three|num:3

### D04 (documents): What did the Bosman ruling change for football transfers?

- Expected: The 1995 European Court of Justice ruling let players in the EU move to another club at the end of their contract without a transfer fee (free agency) and banned quotas on foreign EU players in national leagues.
- Got: The Bosman ruling abolished quota limits on EU players in national leagues and in UEFA competitions, allowing clubs to field any number of EU nationals. It gave EU footballers the right to move to another club for free at the end of their contract, without a transfer fee or the former club’s consent. Players may sign a pre‑contract with a new club when they have six months or less remaining on their current deal. Consequently, clubs can no longer block a move or demand a fee once a player’s contract has expired.  **Sources** 1. [Bosman ruling (Wikipedia), Introduction (`Doc:wiki_bosman_ruling#
- Missing facts: 1995

### D05 (documents): What is the UEFA homegrown player rule for squads in UEFA competitions?

- Expected: In a List A of at most 25 players, at least 8 must be homegrown (locally trained), 4 of them trained by the club itself; a homegrown player was trained for at least three years between the ages of 15 and 21, whatever his nationality.
- Got: 
- Missing facts: num:25, num:8, num:4, num:15, num:21
- Missing citations: Doc:wiki_homegrown_player_rule_uefa

### N03 (no_answer): What is Kylian Mbappé's annual salary at Real Madrid?

- Expected: Refuses: salaries are not in the data (transfermarkt-datasets has no wages) and no document states it; private contract terms are out of scope.
- Got: The player record for Kylian Mbappé (Player:342229) does not contain a salary value; it is listed as null.  **Sources** 1. [Kylian Mbappé (`Player:342229`)](https://www.transfermarkt.com/-/profil/spieler/342229)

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
