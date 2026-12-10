# Graph schema

Reference for the Neo4j graph: labels, properties, relationships, constraints and indexes.

## Three layers of truth

| Layer | Elements | Source | Shown as |
| --- | --- | --- | --- |
| Facts | `Player`, `Club`, `Competition`, `Country`, `Transfer`, `Valuation` and their relationships | Transfermarkt | verified |
| Derived | `PLAYED_WITH`, `SENDS_TO`, properties `pagerank`, `community_id`, `embedding` | computed from the facts | verified (computed) |
| Hypotheses | `Article`, `Rumour`, `PREDICTED_MOVE`, `PREDICTED_LINK` | press + LLM, ML model | rumour or predicted |

## Nodes

| Label | Unique key | Properties |
| --- | --- | --- |
| `Player` | `player_id` (int, Transfermarkt id) | `name`, `position` (Goalkeeper, Defender, Midfield, Attack), `sub_position`, `date_of_birth` (date), `market_value_eur` (int), `foot`, `height_cm`; computed: `embedding` (list of floats) |
| `Club` | `club_id` (int) | `name`; computed: `pagerank` (float), `community_id` (int) |
| `Competition` | `competition_id` (str, e.g. `FR1`) | `name` |
| `Country` | `code` (str, e.g. `FRA`) | `name` |
| `Transfer` | `transfer_id` (str: hash of player + date + origin + destination) | `date` (date), `season` (int, starting year), `fee_eur` (int or null), `is_loan` (bool) |
| `Valuation` | `valuation_id` (str: `<player_id>-<date>`) | `date` (date), `value_eur` (int) |
| `Article` | `url` | `source`, `title`, `published_at` (date) |
| `Rumour` | `rumour_id` (str) | `status` (pending, confirmed, expired, contradicted), `confidence` (0 to 1), `quote` (source sentence), `extracted_at` (datetime); `resolved_on` (date the status left `pending`) |

## Relationships

```
(:Player)-[:MADE]->(:Transfer)
(:Transfer)-[:FROM]->(:Club)
(:Transfer)-[:TO]->(:Club)
(:Player)-[:PLAYS_FOR]->(:Club)                                   // current club
(:Player)-[:HAS_VALUATION]->(:Valuation)
(:Player)-[:CITIZEN_OF]->(:Country)
(:Club)-[:PLAYS_IN {season}]->(:Competition)
(:Competition)-[:IN_COUNTRY]->(:Country)

(:Player)-[:PLAYED_WITH {matches, first_season, last_season}]->(:Player)   // stored once, from the smaller id to the larger; traverse undirected
(:Club)-[:SENDS_TO {count, total_fee_eur}]->(:Club)                         // aggregated from Transfer, null fees excluded from sums

(:Article)-[:REPORTS]->(:Rumour)
(:Rumour)-[:ABOUT]->(:Player)
(:Rumour)-[:TARGET]->(:Club)
(:Rumour)-[:CONFIRMED_BY]->(:Transfer)
(:Player)-[:PREDICTED_MOVE {prob, model_version}]->(:Club)                 // likely destination of a player
(:Club)-[:PREDICTED_LINK {prob, model_version}]->(:Club)                   // predicted new club pair
```

## Constraints and indexes

Defined in `scripts/constraints.cypher` (idempotent): 8 uniqueness constraints (one per key above),
composite index `Player(position, date_of_birth)`, indexes `Player(market_value_eur)`, `Transfer(date)`,
`Rumour(status)`, and two full-text indexes whose **names are relied on by the code**: `player_name_ft` and
`club_name_ft`.

## Modelling choices (summary)

- A transfer is a node: it carries fee, loan flag and date, and a confirmed rumour points to it.
- The 1.8 M appearances are not loaded: they are aggregated into `PLAYED_WITH`.
- `SENDS_TO` is materialised: useful for queries, and the GDS projection becomes trivial.
- Competition depends on the season (`PLAYS_IN {season}`): a club can be promoted or relegated.
- A prediction is never stored in `SENDS_TO` or in `Rumour`.
