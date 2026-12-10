# Assistant test set and evaluation protocol (BDS)

New for the Business Data Science course, evaluated on its own (teacher feedback): this folder holds the
**20-question test set** promised in the proposal ("20 questions on the real data with expected answers, 5 of them
with no answer in our data; we report correct answers, correct citations and correct refusals") and the script that
scores the assistant on it. The older 40-question evaluation of the Graph Databases project (on the mini fixture
graph) is not part of these numbers.

## Files

| File | Role |
|---|---|
| `eval/questions.jsonl` | the test set, one JSON object per line |
| `eval/run_eval.py` | asks the assistant, caches the answers, scores them, writes the report |
| `eval/questions_fresh.jsonl` | the fresh held-out set of 10 questions (see below) |
| `results/rag_eval_v1/` | v1: first run on the 20 questions |
| `results/rag_eval_v2_before_crash_fix/`, `results/rag_eval_v2/` | v2: the 20 questions after the generic fixes, before and after the crash fix |
| `results/rag_eval_fresh_before_crash_fix/`, `results/rag_eval_fresh/` | the fresh set, before and after the crash fix |
| `results/rag_eval/` | default `--out` of `run_eval.py` (currently a copy of the v1 run); same files as below |
| `results/rag_eval/answers.jsonl` | cached responses of `app.agent.service.ask` (one per question) |
| `results/rag_eval/judgements.jsonl` | cached LLM-judge verdicts (only with `--judge`) |
| `results/rag_eval/metrics.json` | overall and per-category metrics plus one row per question |
| `results/rag_eval/report.md` | the same as a readable report, failures shown in detail |
| `tests/test_bds_eval.py` | offline tests of the test set and of the scoring (`pytest tests/test_bds_eval.py -q`) |

## The test set

| Category | Ids | What it exercises |
|---|---|---|
| `graph` (7) | G01-G07 | GraphRAG tools on the real Neo4j graph: filters (G01, G06), club selling pipeline (G02), multi-hop teammate path (G03), value history (G04), PageRank hubs (G05), aggregation (G07) |
| `both` (1) | B01 | one graph fact (most expensive transfer) combined with one regulation (agent fee cap) |
| `documents` (7) | D01-D07 | document RAG: FIFA RSTP Article 5 (three clubs / two official matches), registration periods, loans, Bosman ruling, UEFA homegrown rule, FIFA agent fee caps, UEFA squad cost ratio |
| `no_answer` (5) | N01-N05 | before the data starts (2013), a league outside the 7, a private fact (salary), a future event, a topic absent from the documents |

Three of the four proposal examples are questions and are in the set (G01, D01, N01, flagged
`proposal_example: true`). The fourth is a headline for the classifier ("Chelsea in talks to sign Benfica
midfielder" -> `rumour`); `--classifier` checks it with `classifier.predict.classify` and adds it to the report.

Fields of each item:

- `id`, `question`, `category` (`graph | documents | both | no_answer`), `answerable` (false exactly for `no_answer`);
- `expected_answer`: the short reference answer;
- `must_include`: key facts a correct answer must contain. Text items match whole words only (`Inter` does not
  match `international`, `5%` does not match `15%`). Matching is case- and accent-insensitive (`Joao` =
  `João`); `a|b` accepts either alternative; `num:X` accepts any number of the answer equal to X, written in any
  format (`€222M`, `222 million`, `222,000,000`, `eight`), exact below 10,000 (counts, years, percentages) and
  within 1 % above (so `€2.77bn` matches 2,773,000,000);
- `must_not_include` (optional): facts a correct answer must not state, same syntax; N01 uses it so that a
  refusal that still guesses Bale's 2013 fee (about €100M) is not counted as a correct answer;
- `expected_citations`: graph ids (`Player:581678`, `Club:294`, `Transfer:...`, `Valuation:581678-` as a prefix) or
  documents (`Doc:fifa_rstp_2025`, matched by prefix up to a boundary (`#`, or a prefix ending in `-`), so `Doc:fifa_rstp_2025#article-5`
  counts but `Player:280031` does not satisfy `Player:28003`); `a|b` accepts
  either; empty for unanswerable questions;
- `expected_passage`: for document questions, an exact extract of the passage that holds the answer (used by the
  retrieval-only check);
- `notes`: how the expected answer was verified.

### How the expected answers were verified

- Graph questions: Cypher on the real graph (container `scout-neo4j-demo`, loaded by `scripts/seed_data.py` from
  `data/transfermarkt-datasets.duckdb`, scope GB1, ES1, IT1, L1, FR1, PO1, NL1 from season 2015), using the same
  predicates as the agent's tools (`app/services/players.py` search filters, `app/services/clubs.py` pipeline query,
  GDS `pagerank` property, `shortestPath` on `PLAYED_WITH`). When possible the figure was cross-checked in DuckDB
  directly (Neymar's €222M fee, Bellingham's €180M peak, Chelsea's €2.773bn over 223 transfers, the four
  left-backs of G01).
- Document questions: the passage was located with `grep` in `data/docs/*.txt` and its exact text copied into
  `expected_passage` (a test checks that every passage still exists in its document).
- No-answer questions: checked absent from both sources (no Tottenham -> Real Madrid transfer in the graph, only 7
  `Competition` nodes, no salary field, no Champions League or future results, `grep -il "designated player"` empty).

Time-dependent items: G01 uses ages relative to `date()` (valid until 2027-03-28, when the oldest listed player
turns 23); G05 depends on the last GDS run; all graph figures depend on the dataset snapshot. Re-verify them after
re-seeding the graph.

## Scores

| Score | Definition | Applies to |
|---|---|---|
| Correct answer | answerable: not refused and every `must_include` item found; unanswerable: refused (and its `must_include`, e.g. "2015" for N01, found) | 20 |
| Correct citations | every `expected_citations` item matched by a returned id (`citations[*].id` and the `evidence_ids` of the claims) | 15 answerable |
| Correct refusal | `refused == not answerable` | 20 |
| LLM judge (optional) | `--judge`: the large model compares the answer with `expected_answer`; reported in its own column, never mixed with the deterministic score | 20 |
| Latency | p50 / p95 of the response's `latency_s` (wall time measured by the script if missing) | 20 |
| Retrieval only (optional) | `--retrieval`: `rag.retrieve.search(question, k)` alone; expected document and passage in the top k | 8 document-backed items |

The deterministic check is strict on purpose (an answer that names the right player but not the figure fails); the
report lists the missing facts and citations of each failure so that they can be read and discussed honestly.

## Running

```bash
python -m eval.run_eval --dry-run                 # fake assistant, no network: checks the pipeline
python -m eval.run_eval                           # real run: Neo4j, the document index and the LLM must be up
python -m eval.run_eval --only-missing            # resume: ask only questions without a cached successful answer
python -m eval.run_eval --ids G03 D02             # re-ask some questions, keep the other cached answers
python -m eval.run_eval --score-only --judge      # rescore the cache and add the LLM judge (cached verdicts)
python -m eval.run_eval --score-only --retrieval --classifier
```

The dry run writes to `results/rag_eval_dryrun/` (never to the real results). Its fake assistant answers from the
reference answers but fails G03 (wrong path) and D02 (no citation) on purpose, so its report shows how failures
appear.

Cost: one assistant call per question (about 20 LLM-backed runs of the agent), plus 20 judge calls with `--judge`;
both are cached, so re-scoring is free.

## Fresh held-out set (`eval/questions_fresh.jsonl`)

A **fresh held-out set, written after the v1 evaluation by someone who did not see the fixes**. Its purpose is to
check that the agent fixes made after the v1 run generalise and were not tuned to the 20 questions above (no
overfitting to the test set). It is never used to tune the agent. It was run once after the v1 fixes
(`results/rag_eval_fresh_before_crash_fix/`); that run, like the first v2 run, revealed a crash (malformed writer
JSON), which we fixed generically and then re-ran both sets (`results/rag_eval_fresh/`, `results/rag_eval_v2/`). Only
the first fresh run is fully untouched by tuning; both are reported (report §3.2). Questions that fail are reported
as they are, not fixed one by one.

Ten new questions, same schema and same scoring as `eval/questions.jsonl` (ids prefixed `F`). None is a paraphrase
of the v1 set: they use other leagues, players, rules and question shapes.

| Category | Ids | What it exercises (new compared with v1) |
|---|---|---|
| `graph` (4) | FG01-FG04 | filter: Eredivisie right-backs aged 20 or under (FG01); aggregation by league and season, no dedicated tool (FG02, Premier League €2.91bn in 2023-24); value history: Florian Wirtz (FG03); teammate path: Salah to Lamine Yamal, single 2-hop path via Szczesny (FG04) |
| `documents` (3) | FD01-FD03 | FIFA RSTP solidarity mechanism, 5% from the 12th to the 23rd birthday (FD01); FIFA Football Agent Regulations on minors, six months and CPD course (FD02); UEFA CLFS acceptable deviation, €5M up to €60M (FD03) |
| `no_answer` (3) | FN01-FN03 | before 2015: a 2012 market value, valuations start in January 2015 (FN01); outside the 7 leagues: a transfer between two Scottish clubs, never in the graph although Celtic and Rangers exist as light clubs (FN02); future: Pedri's value in June 2027, a forecast the value history makes tempting (FN03) |

How the expected answers were verified (details in each item's `notes`): graph items with Cypher on the real graph
(bolt 7690, same predicates as the agent's tools) and cross-checked in `data/transfermarkt-datasets.duckdb` (FG01
values and clubs, FG02 exact total 2,909,390,000 over 366 transfers, FG03 18 valuations and €140M peak, FN01 and
FN02 values outside the scope); document items by locating the passage in `data/docs/*.txt` and copying it into
`expected_passage`; no-answer items by checking the data is absent from the graph (no valuation before 2015, 0
transfers between two Scottish clubs, no value after 2026-06-12) and from the documents. Every reference answer,
scored as if it were the assistant's response, gets a correct answer, citations and refusal; the retrieval-only
check finds the expected document and passage in the top 5 for FD01-FD03. Time-dependent: FG01 is valid until
2027-06-01 (Givairo Read turns 21); all graph figures depend on the dataset snapshot.

Running it (always with its own `--out`, otherwise its answers are merged into the v1 cache and the v1 report is
overwritten):

```bash
python -m eval.run_eval --questions eval/questions_fresh.jsonl --out results/rag_eval_fresh            # 10 assistant calls
python -m eval.run_eval --questions eval/questions_fresh.jsonl --out results/rag_eval_fresh --score-only --retrieval
```

`--dry-run` also runs on this file, but its fake assistant only knows the v1 questions, so on the fresh set it
refuses everything: the dry run checks the pipeline, not the scores.
