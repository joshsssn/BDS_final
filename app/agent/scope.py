"""What the assistant's data covers, and the refusals that say why an answer is not in it (BDS project).

Refusals are fixed text built from deterministic rules, never from the LLM: a refusal must not hallucinate.

- `coverage_refusal`: refuse before any LLM call when the question asks for a transfer figure from before the
  first season of the data (the proposal's example: "What fee did Real Madrid pay Tottenham in 2013?").
- `needs_documents`: rule and regulation vocabulary, used to add the documents to a graph question.
- `not_in_data_answer`: the "not in our data" answer, with the reason when the question shows it.
"""

import re

from app.config import get_settings

LEAGUES = "Premier League, LaLiga, Serie A, Bundesliga, Ligue 1, Liga Portugal and Eredivisie"

# Leagues and competitions people ask about that the graph does not hold.
OTHER_LEAGUES = re.compile(
    r"\b(mls|major league soccer|saudi pro league|saudi|championship|efl|league one|league two|serie b|"
    + r"2\. bundesliga|segunda divisi[oó]n|ligue 2|scottish premiership|s[üu]per lig|belgian pro league|"
    + r"jupiler|brasileir[aã]o|s[ée]rie a brazil|liga mx|j[1.]? ?league|chinese super league|a-league|"
    + r"russian premier league|argentin\w* primera|women'?s super league|wsl|nwsl)\b",
    re.IGNORECASE,
)
_YEAR = re.compile(r"\b(19[5-9]\d|20[0-4]\d)\b")
# Birth years are filters on players the graph holds ("born after 2002"), not dates of the transfer data.
_BIRTH_YEAR = re.compile(
    r"\b(?:born|birth(?:\s*year)?|date of birth|dob|generation|class of)\b[^.?!\d]{0,25}"
    + r"(?:19[5-9]\d|20[0-4]\d)(?:\s*(?:,|or|and|-|to)\s*(?:19[5-9]\d|20[0-4]\d))*",
    re.IGNORECASE,
)
# A question about a transfer figure or a move (what the graph would hold if it went back that far).
_TRANSFER_FACT = re.compile(
    r"\b(fees?|paid|pay|pays|cost|costs|spent|spend|sold|sell|bought|buy|signed|signing|sign|transfer(?:red|s)?|"
    + r"valued?|valuation|worth|price|joined|moved?|loaned)\b",
    re.IGNORECASE,
)
# Rules, history and context: the documents may answer these whatever the year.
_CONTEXT = re.compile(
    r"\b(rules?|ruling|regulations?|law|laws|article|court|case|judgment|history|historic\w*|founded|stadium|"
    + r"title|titles|won|champions?|trophy|trophies|record)\b",
    re.IGNORECASE,
)
_RULES = re.compile(
    r"\b(rules?|regulations?|regulated|allowed|permitted|legal|eligib\w+|registration|registered|register|"
    + r"transfer windows?|windows? (?:open|close)s?|homegrown|home-grown|bosman|webster|article \d+\w*|fifa|uefa|"
    + r"financial fair play|ffp|squad cost|licen[cs]ing|agent fees?|third[- ]party ownership|tpo|"
    + r"solidarity|training compensation|release clauses?|buyout clauses?|can a (?:player|club)|is it possible)\b",
    re.IGNORECASE,
)


def first_season() -> int:
    """First season of the transfer data (`SCOPE_FROM_SEASON`, 2015)."""
    return get_settings().scope_from_season


def season_label(start: int) -> str:
    """2015 -> `2015/16`."""
    return f"{start}/{(start + 1) % 100:02d}"


def old_years(question: str) -> list[int]:
    """Years in the question that are before the first season of the data (birth years do not count)."""
    dated = _BIRTH_YEAR.sub(" ", question)
    return sorted({int(year) for year in _YEAR.findall(dated) if int(year) < first_season()})


def coverage_refusal(question: str) -> str | None:
    """Refusal for a transfer figure older than the data (None when the rule does not apply)."""
    years = old_years(question)
    if not years or not _TRANSFER_FACT.search(question) or _CONTEXT.search(question):
        return None
    return (
        f"I cannot answer this from our data: our transfer records and market values start with the "
        f"{season_label(first_season())} season ({LEAGUES}), so {years[0]} is not covered. "
        "I will not guess the figure."
    )


def needs_documents(question: str) -> bool:
    """True when the question uses rule or regulation vocabulary (the documents may hold part of the answer)."""
    return bool(_RULES.search(question))


def scope_reason(question: str) -> str:
    """Why the question is outside our data, when the question itself shows it ('' otherwise)."""
    years = old_years(question)
    if years:
        return f"Our transfer data starts with the {season_label(first_season())} season, so {years[0]} is not covered."
    league = OTHER_LEAGUES.search(question)
    if league:
        return f"Our transfer data covers 7 leagues only ({LEAGUES}), not the {league.group(0)}."
    return ""


def not_in_data_answer(question: str, documents_searched: bool = False) -> str:
    """Fixed 'not in our data' answer, with the reason when the question shows it."""
    reason = scope_reason(question)
    if not reason:
        reason = (
            f"Our sources are Transfermarkt data on 7 leagues ({LEAGUES}) since {season_label(first_season())}, "
            "and the FIFA and UEFA regulations and Wikipedia pages on the leagues, transfer rules and main clubs"
        )
        reason += ": no passage of them answers this question." if documents_searched else "."
    return f"This is not in our data, so I will not answer it. {reason}"
