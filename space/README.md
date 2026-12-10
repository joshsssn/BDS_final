---
title: Football Scout Assistant
emoji: ⚽
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
startup_duration_timeout: 30m
pinned: false
license: mit
short_description: GraphRAG + document RAG scout and a headline classifier
---

# Football Scout Assistant

A scouting assistant for football transfers (Business Data Science course project, AIDAMS).

Code: <https://github.com/joshsssn/BDS_final> · Model: <https://huggingface.co/Joshssn/football-transfer-headline-classifier> · Graph dump: <https://huggingface.co/datasets/Joshssn/football-scout-graph>

- **Ask the scout.** Questions about players, clubs, transfers and market values are answered from a Neo4j
  knowledge graph of 7 European leagues since 2015 (GraphRAG: a LangGraph agent plans up to 6 parameterised graph
  tool calls, and a deterministic verifier removes any claim whose graph ids or figures are not in the retrieved
  data). Questions about rules and context (FIFA transfer and agent regulations, UEFA financial sustainability,
  leagues, loans, the Bosman ruling...) are answered from an embedding index over regulation and Wikipedia
  passages. Every claim is cited; when neither source holds the answer, the assistant says so instead of guessing.
- **Classify a headline.** A DistilBERT-class encoder fine-tuned on labelled transfer headlines tags a headline as
  *rumour*, *confirmed*, *denied / collapsed* or *not a transfer*, with class probabilities.

## Try

- "Which left-backs under 23 are valued below €10M in the Premier League?"
- "Can a player be registered with three clubs in one season?"
- Headline: "Chelsea in talks to sign Benfica midfielder"
- "What fee did Real Madrid pay Tottenham in 2013?" (no answer in the data: the graph starts in 2015)

## Data and licences

- Facts: [transfermarkt-datasets](https://github.com/dcaribou/transfermarkt-datasets) (CC0), loaded into Neo4j;
  the graph dump is published as the dataset
  [Joshssn/football-scout-graph](https://huggingface.co/datasets/Joshssn/football-scout-graph).
- Documents: FIFA and UEFA regulations (© FIFA/UEFA, text extracts with their official source URL) and English Wikipedia pages
  (CC BY-SA 4.0). The full list is in the app's "About / limits" tab.
- Headlines: headline, URL and label only, never the article text.

## Limits

Data stops at the last dataset refresh and covers only the 7 leagues since 2015; market values are Transfermarkt
estimates; predicted moves and rumours are labelled as such and never presented as facts; the public demo has a
small LLM budget (a cooldown per visitor and a daily cap).

## How it runs

One Docker container: Neo4j 5 Community (+ the GDS plugin, used for embedding similarity at query time; every graph
score is precomputed) listening on localhost only, loaded at image build time from the graph dump, and the Gradio
app on port 7860. The LLM is called through an OpenAI-compatible API whose key is a Space secret.
