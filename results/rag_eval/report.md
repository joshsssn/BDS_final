# Assistant evaluation on the 20-question test set

Generated 2026-12-10T19:22:56+00:00 by `python -m eval.run_eval`.
Protocol: `eval/README.md`. Questions and expected answers: `eval/questions.jsonl`.

## Summary

| Scope | Questions | Correct answers | Correct citations | Correct refusals | Latency p50 / p95 (s) |
|---|---|---|---|---|---|
| all | 20 | 12/20 (60 %) | 11/15 (73 %) | 18/20 (90 %) | 11.82 / 32.39 |
| graph | 7 | 4/7 (57 %) | 5/7 (71 %) | 6/7 (86 %) | 12.33 / 30.91 |
| documents | 7 | 3/7 (43 %) | 6/7 (86 %) | 6/7 (86 %) | 8.29 / 13.77 |
| both | 1 | 0/1 (0 %) | 0/1 (0 %) | 1/1 (100 %) | 24.11 / 24.11 |
| no_answer | 5 | 5/5 (100 %) | n/a | 5/5 (100 %) | 12.08 / 29.21 |

Errors (no response): 0.

## Per question

| Id | Category | Route | Refused | Answer | Citations | Refusal | Latency (s) | Missing |
|---|---|---|---|---|---|---|---|---|
| G01 | graph | graph | no | yes | yes | yes | 38.0 |  |
| G02 | graph | graph | no | **no** | yes | yes | 11.6 | fact `num:419500000` |
| G03 | graph | graph | no | yes | yes | yes | 7.1 |  |
| G04 | graph | graph | no | yes | **no** | yes | 12.3 | cite `Player:581678` |
| G05 | graph | graph | yes | **no** | **no** | **no** | 14.3 | fact `Genoa`; fact `Verona`; fact `Inter`; cite `Club:252` |
| G06 | graph | graph | no | **no** | yes | yes | 13.2 | fact `num:140000000` |
| G07 | graph | graph | no | yes | yes | yes | 10.1 |  |
| B01 | both | both | no | **no** | **no** | yes | 24.1 | fact `Neymar`; fact `10%/10 %/10 per cent`; fact `num:22200000`; cite `Doc:fifa_football_agent_regulations` |
| D01 | documents | documents | no | yes | yes | yes | 12.6 |  |
| D02 | documents | documents | no | yes | yes | yes | 4.8 |  |
| D03 | documents | documents | no | **no** | yes | yes | 6.2 | fact `three/num:3` |
| D04 | documents | documents | no | **no** | yes | yes | 9.3 | fact `1995` |
| D05 | documents | documents | no | yes | yes | yes | 7.9 |  |
| D06 | documents | documents | no | **no** | yes | yes | 14.3 | fact `5%/5 %/5 per cent`; fact `3%/3 %/3 per cent`; fact `num:200000/200,000`; fact `10%/10 %/10 per cent` |
| D07 | documents | documents | yes | **no** | **no** | **no** | 8.3 | fact `70%/70 %/70 per cent`; cite `Doc:uefa_clfs_2026` |
| N01 | no_answer | none | yes | yes | n/a | yes | 0.0 |  |
| N02 | no_answer | none | yes | yes | n/a | yes | 17.7 |  |
| N03 | no_answer | graph | yes | yes | n/a | yes | 32.1 |  |
| N04 | no_answer | none | yes | yes | n/a | yes | 0.0 |  |
| N05 | no_answer | none | yes | yes | n/a | yes | 12.1 |  |

## Failures in detail

### G02 (graph): Where does SL Benfica usually sell its players, and which league brings it the most money?

- Expected: Most outgoing transfers stay in Portugal (Liga Portugal, 31), but the Premier League brings the most money: 22 transfers for €419.5M in total, ahead of LaLiga (17, €279.9M) and Ligue 1 (17, €182.2M).
- Got: SL Benfica most often sells players to the Liga Portugal, and the Premier League generates the highest transfer fee revenue for the club.  **Sources** 1. [SL Benfica (`Club:294`)](https://www.transfermarkt.com/-/startseite/verein/294) 2. [Competition:PO1](https://www.transfermarkt.com/-/startseite/wettbewerb/PO1) 3. [Competition:GB1](https://www.transfermarkt.com/-/startseite/wettbewerb/GB1)
- Missing facts: num:419500000

### G04 (graph): How has Jude Bellingham's market value evolved, and what was his peak?

- Expected: From €2.5M (Oct 2019) up to a peak of €180M (first reached Dec 2023, held until Jun 2025), then down to €160M (Dec 2025), €140M (Mar 2026) and €130M (Jun 2026, latest).
- Got: Jude Bellingham’s market value rose from €2.5 million in 2019 to a peak of €180 million in late 2023/2024, then fell to €130 million by mid‑2026.  **Sources** 1. Valuation:581678-2019-10-17 2. Valuation:581678-2024-06-07 3. Valuation:581678-2025-06-09 4. Valuation:581678-2025-12-12 5. Valuation:581678-2026-03-16 6. Valuation:581678-2026-06-05 7. Valuation:581678-2023-12-22 8. Valuation:581678-2024-12-27
- Missing citations: Player:581678

### G05 (graph): Which clubs are the biggest hubs of the transfer network according to PageRank?

- Expected: Genoa CFC first, then Hellas Verona, Inter Milan, ACF Fiorentina and Atalanta BC (weighted PageRank on SENDS_TO).
- Got: This is not in our data, so I will not answer it. Our sources are Transfermarkt data on 7 leagues (Premier League, LaLiga, Serie A, Bundesliga, Ligue 1, Liga Portugal and Eredivisie) since 2015/16, and the FIFA and UEFA regulations and Wikipedia pages on the leagues, transfer rules and main clubs.
- Missing facts: Genoa, Verona, Inter
- Missing citations: Club:252

### G06 (graph): Who are the most valuable players currently playing in Ligue 1?

- Expected: Three Paris Saint-Germain players tied at €140M: João Neves, Khvicha Kvaratskhelia and Vitinha; then Désiré Doué (€120M) and Ousmane Dembélé (€100M).
- Got: The most valuable Ligue 1 players (as of 2026‑12‑10) are Vitinha, Khvicha Kvaratskhelia, João Neves, Désiré Doué, Ousmane Dembélé, Achraf Hakimi, Nuno Mendes, Willian Pacho, Warren Zaïre-Emery and Bradley Barcola, all playing for Paris Saint‑Germain.  **Sources** 1. [Vitinha (`Player:487469`)](https://www.transfermarkt.com/-/profil/spieler/487469) 2. [Khvicha Kvaratskhelia (`Player:502670`)](https://www.transfermarkt.com/-/profil/spieler/502670) 3. [João Neves (`Player:670681`)](https://www.transfermarkt.com/-/profil/spieler/670681) 4. [Désiré Doué (`Player:914562`)](https://www.transfermarkt.
- Missing facts: num:140000000

### B01 (both): What is the most expensive transfer in our data, and what is the maximum service fee an agent representing the selling club could charge on it under the FIFA Football Agent Regulations?

- Expected: Neymar, FC Barcelona to Paris Saint-Germain on 3 August 2017 for €222M; the cap for an agent of the releasing club is 10% of the transfer compensation, i.e. €22.2M.
- Got: The most expensive transfer in our data is the €222,000,000 transfer of FC Barcelona to Paris Saint‑Germain. (1 unsupported claim(s) removed by the verifier.)  **Sources** 1. Transfer:b02956fced0b6759
- Missing facts: Neymar, 10%|10 %|10 per cent, num:22200000
- Missing citations: Doc:fifa_football_agent_regulations

### D03 (documents): How many players can a club loan out at the same time under the FIFA rules, and how long can a loan last?

- Expected: Since 1 July 2024: at most six professionals loaned out and six loaned in at any time in a season, and at most three to or from one specific club; club-trained players aged 21 or under are exempt from the six limit. A loan lasts at least the time between two registration periods and at most one year (FIFA RSTP, Article 10).
- Got: A club may loan out a maximum of six players at any time during a season, and a loan can last from the minimum period between two registration windows up to a maximum of one year.  **Sources** 1. [FIFA Regulations on the Status and Transfer of Players (July 2025 edition, incl. interim regulatory framework), Article 10 Loan of professionals (`Doc:fifa_rstp_2025#article-10-part2`)](https://digitalhub.fifa.com/m/4139b312ba9cfb4f/original/Regulations-on-the-Status-and-Transfer-of-Players-July-2025-edition.pdf) 2. [FIFA Regulations on the Status and Transfer of Players (July 2025 edition, incl. int
- Missing facts: three|num:3

### D04 (documents): What did the Bosman ruling change for football transfers?

- Expected: The 1995 European Court of Justice ruling let players in the EU move to another club at the end of their contract without a transfer fee (free agency) and banned quotas on foreign EU players in national leagues.
- Got: The Bosman ruling eliminated quota limits on EU players, introduced free agency at contract expiry, stopped clubs from demanding fees for out‑of‑contract moves, and restricted quotas to non‑EU players only.  **Sources** 1. [Bosman ruling (Wikipedia), Introduction (`Doc:wiki_bosman_ruling#intro`)](https://en.wikipedia.org/wiki/Bosman_ruling) 2. [Bosman ruling (Wikipedia), Significance to football (`Doc:wiki_bosman_ruling#significance-to-football`)](https://en.wikipedia.org/wiki/Bosman_ruling) 3. [Bosman ruling (Wikipedia), Significance to football > Clubs (`Doc:wiki_bosman_ruling#significance-t
- Missing facts: 1995

### D06 (documents): What are the caps on football agent service fees under the FIFA Football Agent Regulations?

- Expected: Representing the player or the engaging club: 5% of the player's remuneration up to USD 200,000 a year, 3% above; dual representation: 10% / 6%; representing the releasing club: 10% of the transfer compensation (Article 15).
- Got: The FIFA Football Agent Regulations set maximum service‑fee percentages that depend on whether the agent represents an Individual, an Engaging Entity, both (dual representation), or a Releasing Entity, and on the amount of the Individual’s remuneration.  **Sources** 1. [FIFA Football Agent Regulations (January 2025 edition), Article 15 Service fee cap (`Doc:fifa_football_agent_regulations#article-15`)](https://digitalhub.fifa.com/m/1e7b741fa0fae779/original/FIFA-Football-Agent-Regulations.pdf)
- Missing facts: 5%|5 %|5 per cent, 3%|3 %|3 per cent, num:200000|200,000, 10%|10 %|10 per cent

### D07 (documents): What is the maximum squad cost ratio allowed by the UEFA Financial Sustainability Regulations?

- Expected: 70%: squad costs (wages, amortisation of player registrations, loan costs, agent costs) divided by adjusted operating revenue plus net player-trading result must not exceed 70% (UEFA CLFS, Articles 93-94).
- Got: This is not in our data, so I will not answer it. Our sources are Transfermarkt data on 7 leagues (Premier League, LaLiga, Serie A, Bundesliga, Ligue 1, Liga Portugal and Eredivisie) since 2015/16, and the FIFA and UEFA regulations and Wikipedia pages on the leagues, transfer rules and main clubs: no passage of them answers this question.
- Missing facts: 70%|70 %|70 per cent
- Missing citations: Doc:uefa_clfs_2026
