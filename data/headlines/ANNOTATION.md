# Annotation protocol of the headline dataset

Each headline was labelled independently by two LLM annotators (Claude models, run as separate agents that did not
see each other's labels), in batches of 100 to 150 headlines read from `raw.csv`:

- **Annotator A** was told: "Label each headline carefully."
- **Annotator B** was told: "Work skeptically: ask what a careful scout would conclude is actually known before
  labelling."

When A and B disagreed, a third LLM agent (the **adjudicator**) saw the headline and both labels and chose the final
label with the same guidelines. The raw labels of A and B and the final label are in `annotations.csv`; agreement and
Cohen's kappa are computed from that file by `classifier/build_dataset.py`.

Before the human check, an AI assistant pre-reviewed the disagreements for consistency with the guidelines; its
opinion is in the `ai_suggestion` / `ai_note` columns of `human_check.csv` and is never applied automatically. A human
reviewer then checked every headline of `human_check.csv` (all disagreements plus a stratified random sample) and
wrote a label in `human_label` only where the label was wrong; those corrections were applied to the `final` column of
`annotations.csv`, and the counts and the list of corrections are in `human_check_summary.json`.

## Guidelines given to every annotator (verbatim)

Classes (exactly one per headline):
- rumour: a possible player transfer/loan between clubs that is NOT official: interest, talks, bids made, "set to",
  "close to", "eyeing", agreed personal terms, medical scheduled, journalist claims.
- confirmed: a player transfer or loan officially completed/announced: "signs", "joins", "completes move", "seals
  loan", club announces signing, unveiled.
- denied_collapsed: a reported/possible player move that is off: talks collapsed, deal off, bid rejected and walked
  away, player/club/agent denies, U-turn, move blocked, failed medical, player stays/rejects move.
- not_transfer: everything else: match reports, injuries, manager/coach appointments or sackings, contract extensions
  at the same club, finances, opinion with no specific move.
Judge only from the headline text. "drop" only for garbage (not football, not English, nonsense).

Convention for an ambiguous case: a rejected bid on its own (negotiation still open) is `rumour`;
`denied_collapsed` needs the move to be off.

## Sources and terms

- `rss_random` sample (ids h0001-h1200): a random sample of 1,200 of the 2,179 headlines read in December 2026 from the public RSS
  feeds of football news sites (one request per feed, identified user agent; robots.txt allows these feed URLs).
- `targeted_archive` sample (ids h2180 and above): headlines from Internet Archive (Wayback Machine) snapshots of the
  BBC, Sky Sports and Daily Mail football RSS feeds during the 2023-2025 transfer windows, selected with keyword cues
  to oversample transfer stories (so its class mix is not the natural one).
- Only the headline, URL, source, date and label are published, never article text; the raw Wayback feed snapshots
  (`data/headlines/cache/wayback/`, which also hold the feeds' short descriptions) are kept local and are not in the
  repository, and `raw.csv` is the frozen headline-level collection. Several publishers (BBC, Guardian, Daily Mail)
  state in their robots.txt a reservation against text-and-data mining and AI training on their content; the
  course repository is public, so this headline-level dataset is shared only for this non-commercial university
  course project, not for reuse.

## Excluded sources

192 headlines of the live sample are not in the cache of the RSS feeds we fetched: 181 from talkSPORT (100),
Football365 (46) and TEAMtalk (35), and 11 from Sky Sports, Daily Mail and FourFourTwo, whose feeds we did read. They
most likely came from the GDELT index in the first collection run, but we could not trace them. talkSPORT,
Football365 and TEAMtalk disallow generic agents on "/" in their robots.txt, so all their headlines are excluded from `labelled.csv`, `train.csv` and `test.csv` (`EXCLUDED_SOURCES` in `classifier/build_dataset.py`).
