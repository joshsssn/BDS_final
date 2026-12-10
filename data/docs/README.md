# Document corpus (document RAG)

This folder holds the text corpus that the assistant searches when it answers questions about football rules and context, for example "Can a player be registered with three clubs in one season?". Every answer built from it cites a passage: the document ID plus the nearest heading (for example `fifa_rstp_2025`, "Article 5 Registration").

- **46 documents**: 3 official regulations and 43 English Wikipedia articles.
- About **1.87 million characters** (about 1.9 MB) of UTF-8 plain text, one `<doc_id>.txt` file per document.
- `manifest.csv` lists each document: `doc_id,title,source_url,license,kind,retrieved` (`kind` is `regulation` or `wikipedia`).
- All files were retrieved on 2026-12-10.

## File format

Each `.txt` file starts with a short header, then a blank line, then the body:

```
Title: <title>
Source: <URL>
License: <licence>

<body>
```

Headings stay on lines of their own so that passages can be cited:

- **FIFA RSTP**: `Article 5 Registration`, `Article 18ter Third-party ownership of players’ economic rights`, and for the annexes `Annexe 3 International transfer of players and transfer matching system` / `Annexe 3 Article 5 TMS user requirements`. Numbered paragraphs (`1.`, `2.`, `4. Players may be registered with a maximum of three clubs…`) keep their original numbers.
- **FIFA Football Agent Regulations and UEFA CLFS**: `Article 15 Service fee cap`, `Article 93 Calculation of squad cost ratio`.
- **Wikipedia**: MediaWiki section markers `== History ==` and `=== Out on loan ===`.

## Regulations (kind = `regulation`)

| doc_id | Document | Edition |
|---|---|---|
| `fifa_rstp_2025` | FIFA Regulations on the Status and Transfer of Players (RSTP), incl. interim regulatory framework | July 2025 (the edition in force on the retrieval date) |
| `fifa_football_agent_regulations` | FIFA Football Agent Regulations (FFAR) | Approved 10 December 2024, in force 1 January 2025 |
| `uefa_clfs_2026` | UEFA Club Licensing and Financial Sustainability Regulations | Edition 2026 (enclosure 1 of UEFA circular letter 27/2026) |

- **Sources**: the text was extracted with `pypdf` from the official PDFs. The FIFA PDFs come from `digitalhub.fifa.com`; the UEFA PDF comes from the official circular ZIP on `editorial.uefa.com`, which the UEFA club licensing page links to.
- **Licence**: these are official public regulations, © FIFA / UEFA. The plain-text extracts are included in this (public) repository and in the Space index only so the pipeline runs end to end, for this non-commercial educational project; the official PDFs at the URLs in `manifest.csv` (also in each file header) are the authoritative source. The regulations are kept whole.
- **Cleaning**: page numbers and page decorations (repeated annex side titles) were removed, and article headings were normalised to the `Article N Title` form.
- **Check**: Article 5 of the RSTP says that "Players may be registered with a maximum of three clubs during one season. During this period, a player is only eligible to play official matches for two clubs" (paragraph 4).
- **Note on the RSTP edition**: FIFA approved a new RSTP on 10 June 2026, coming into force on 1 January 2027. No official PDF URL for it could be found on FIFA's sites, so the corpus uses the July 2025 edition, which is still in force on the retrieval date. Replace `fifa_rstp_2025` once the 2027 text is needed.

## Wikipedia articles (kind = `wikipedia`)

- **Source**: English Wikipedia, through the MediaWiki API (`action=query&prop=extracts&explaintext=1&redirects=1`) with a descriptive User-Agent and polite rate limiting.
- **Licence**: text by Wikipedia contributors, under the **CC BY-SA 4.0** licence (https://creativecommons.org/licenses/by-sa/4.0/). Attribution is the article URL in `manifest.csv` and in each file header. Any redistribution of these files must keep the same licence.
- **Removed**: the "References", "External links", "See also", "Notes", "Further reading", "Bibliography" and similar sections; sections left empty after plain-text extraction (for example squad tables); and repeated table boilerplate.

The articles cover:

- **Leagues**: Premier League, La Liga, Serie A, Bundesliga, Ligue 1, Primeira Liga, Eredivisie.
- **Transfer rules and concepts**:
  - Transfer window and Transfer (association football).
  - Loan (sports): the title "Loan (association football)" redirects to it.
  - Bosman ruling, Webster ruling, and Lassana Diarra, which covers the 2024 CJEU ruling on the FIFA transfer rules.
  - Homegrown Player Rule (UEFA) and Homegrown Player Rule (England).
  - UEFA Financial Fair Play Regulations.
  - Sports agent: the title "Football agent" redirects to it.
  - Free transfer (association football) and Free agent.
  - Buyout clause: the title "Release clause" redirects to it.
  - Third-party ownership in association football.
- **Scouting context**: Association football positions, Expected goals, Scout (sport).
- **Clubs**: Real Madrid CF, FC Barcelona, Atlético Madrid, Manchester City F.C., Manchester United F.C., Liverpool F.C., Arsenal F.C., Chelsea F.C., Tottenham Hotspur F.C., FC Bayern Munich, Borussia Dortmund, Juventus FC, AC Milan, Inter Milan, Paris Saint-Germain FC, S.L. Benfica, FC Porto, AFC Ajax, PSV Eindhoven.

Two topics are not covered:

- **Sell-on clause**: no separate English Wikipedia article exists. Sell-on terms are mentioned only in passing, in the regulations and the Webster ruling article.
- **Squad number**: left out on purpose, because it is not relevant to the assistant's use cases.
