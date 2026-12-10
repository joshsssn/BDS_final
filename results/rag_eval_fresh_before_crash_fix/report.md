# Assistant evaluation on the 20-question test set

Generated 2026-12-10T19:48:58+00:00 by `python -m eval.run_eval`.
Protocol: `eval/README.md`. Questions and expected answers: `eval/questions.jsonl`.

## Summary

| Scope | Questions | Correct answers | Correct citations | Correct refusals | Latency p50 / p95 (s) |
|---|---|---|---|---|---|
| all | 10 | 7/10 (70 %) | 5/7 (71 %) | 8/10 (80 %) | 13.01 / 29.71 |
| graph | 4 | 2/4 (50 %) | 2/4 (50 %) | 2/4 (50 %) | 12.86 / 33.16 |
| documents | 3 | 2/3 (67 %) | 3/3 (100 %) | 3/3 (100 %) | 18.53 / 19.58 |
| no_answer | 3 | 3/3 (100 %) | n/a | 3/3 (100 %) | 12.48 / 20.38 |

Errors (no response): 1.

## Per question

| Id | Category | Route | Refused | Answer | Citations | Refusal | Latency (s) | Missing |
|---|---|---|---|---|---|---|---|---|
| FG01 | graph | graph | no | yes | yes | yes | 36.6 |  |
| FG02 | graph | none | yes | **no** | **no** | **no** | 5.2 | fact `num:2909390000`; cite `Competition:GB1` |
| FG03 | graph | graph | no | yes | yes | yes | 12.2 |  |
| FG04 | graph |  | no | **no** | **no** | **no** | 13.5 | error: ValidationError: 1 validation error for AgentDraft
claims.0.text
  Field required [type=missing, input_value={'claim': 'Mohamed\u202fS...4058', 'Player:937958']}, input_type=dict]
    For further information visit https://errors.pydantic.dev/2.14/v/missing |
| FD01 | documents | documents | no | yes | yes | yes | 19.7 |  |
| FD02 | documents | documents | no | **no** | yes | yes | 8.7 | fact `six months/6 months` |
| FD03 | documents | documents | no | yes | yes | yes | 18.5 |  |
| FN01 | no_answer | none | yes | yes | n/a | yes | 0.0 |  |
| FN02 | no_answer | none | yes | yes | n/a | yes | 12.5 |  |
| FN03 | no_answer | none | yes | yes | n/a | yes | 21.3 |  |

## Failures in detail

### FG02 (graph): Which of the seven leagues spent the most on transfer fees in the 2023-24 season, and how much?

- Expected: The Premier League: about €2.91bn over 366 incoming transfers with a known fee, far ahead of Ligue 1 (€1.15bn), Serie A (€1.05bn) and the Bundesliga (€0.85bn); the Eredivisie spent the least (€0.24bn).
- Got: This is not in our data, so I will not answer it. Our sources are Transfermarkt data on 7 leagues (Premier League, LaLiga, Serie A, Bundesliga, Ligue 1, Liga Portugal and Eredivisie) since 2015/16, and the FIFA and UEFA regulations and Wikipedia pages on the leagues, transfer rules and main clubs.
- Missing facts: num:2909390000
- Missing citations: Competition:GB1

### FG04 (graph): How is Mohamed Salah linked to Lamine Yamal through the players they have played with?

- Expected: They never played together; the only shortest link is two hops through goalkeeper Wojciech Szczesny, who played 62 matches with Salah (AS Roma) and 20 with Lamine Yamal (FC Barcelona).
- Got: 
- Missing facts: Szczesny
- Missing citations: Player:148455, Player:937958, Player:44058

### FD02 (documents): When may a football agent first approach a minor, and what must the agent do before representing one?

- Expected: No more than six months before the minor reaches the age at which they may sign their first professional contract, and only with the prior written consent of the legal guardian; the agent must first complete the designated CPD course on minors (and meet local law). No service fee may be received for a minor unless the player signs a professional contract (FIFA Football Agent Regulations, Article 13 and Article 14 paragraph 9).
- Got: A football agent may make an Approach to a minor (or the minor’s legal guardian) only within the six‑month period immediately preceding the age at which the minor is legally allowed to sign his or her first professional contract, and only after obtaining the guardian’s prior written consent. Before the agent can represent the minor, the agent must successfully complete the designated CPD course on minors and comply with any additional legal requirements for representing a minor in the country or territory where the minor will be employed.  **Sources** 1. [FIFA Football Agent Regulations (Janua
- Missing facts: six months|6 months
