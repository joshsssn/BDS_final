"""Collect football transfer-news headlines for the 4-class headline classifier.

Classes the headlines will later be labelled with:
    rumour, confirmed, denied_collapsed, not_transfer

What this script does
---------------------
1. Reads public RSS feeds (Guardian, BBC Sport, Sky Sports, and other English
   football outlets that publish RSS for syndication).
2. Queries the GDELT DOC 2.0 API (public, free) with many targeted queries, so
   that the rarer classes (confirmed deals, collapsed/denied deals) are well
   represented, plus generic football queries for ``not_transfer``.
3. Cleans the headlines (site suffixes, HTML entities, GDELT spacing artefacts),
   keeps English football items only, removes near-duplicates
   (case/punctuation-insensitive) and headlines shorter than 4 words.
4. Shuffles with a fixed seed (42) and writes ``data/headlines/raw.csv`` with
   columns ``id, headline, url, source, published``.

Only the headline, its URL, the source name and the publication date are kept.
Article text is never downloaded.

Politeness
----------
* RSS: one request per feed, 1 second between requests, identified User-Agent,
  and robots.txt is checked for every host first (disallowed feeds are skipped).
  Sites whose robots.txt forbids generic agents are not in the source list.
* GDELT: at least ``GDELT_MIN_INTERVAL`` seconds between calls (GDELT asks for
  at most one call every 5 s), exponential back-off on HTTP 429 or on its
  "Please limit requests" message; GDELT is abandoned for the run after three
  queries in a row are refused.
* Every GDELT answer is cached in ``data/headlines/cache/gdelt``; a rerun only
  calls the API for queries that are not cached yet (``--refresh`` ignores the
  cache).
* Every RSS run is saved as a snapshot in ``data/headlines/cache/rss`` and all
  snapshots are merged, so running the script again later grows the pool.

Note: ids (h0001, ...) are reassigned on each run. Once labelling has started,
join labels on ``url`` (or keep the labelled file separate) rather than on id.

Usage
-----
    python -m classifier.collect_headlines              # RSS + GDELT
    python -m classifier.collect_headlines --no-gdelt   # RSS only
    python -m classifier.collect_headlines --no-rss     # GDELT + cached RSS snapshots
    python -m classifier.collect_headlines --refresh    # ignore GDELT cache
    python -m classifier.collect_headlines --max-rows 0 # no cap on output size
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import random
import re
import sys
import time
import unicodedata
import urllib.robotparser
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import quote, urlsplit

import feedparser
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "headlines"
OUT_CSV = OUT_DIR / "raw.csv"
CACHE_DIR = OUT_DIR / "cache" / "gdelt"
RSS_SNAPSHOT_DIR = OUT_DIR / "cache" / "rss"

SEED = 42
USER_AGENT = "FootballScoutAssistant/1.0 (university research project; headline collection)"
RSS_DELAY = 1.0
GDELT_MIN_INTERVAL = 7.0
GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"

# --------------------------------------------------------------------------- #
# Sources
# --------------------------------------------------------------------------- #
GUARDIAN_TAGS = [
    "football", "football/transfer-window", "football/premierleague",
    "football/championship", "football/championsleague", "football/uefa-europa-league",
    "football/laligafootball", "football/serieafootball", "football/bundesligafootball",
    "football/ligue1football", "football/scottishpremierleague", "football/womensfootball",
    "football/fa-cup", "football/world-cup-2026",
    "football/arsenal", "football/astonvilla", "football/bournemouth", "football/brentford",
    "football/burnley", "football/chelsea", "football/crystalpalace",
    "football/everton", "football/fulham", "football/leedsunited", "football/liverpool",
    "football/manchestercity", "football/manchester-united", "football/newcastleunited",
    "football/nottinghamforest", "football/sunderland", "football/tottenham-hotspur",
    "football/westhamunited", "football/wolves", "football/leicestercity",
    "football/southampton", "football/ipswichtown", "football/celtic", "football/rangers",
    "football/barcelona", "football/realmadrid", "football/bayernmunich",
    "football/juventus", "football/internazionale",
    "football/acmilan", "football/atleticomadrid", "football/borussiadortmund",
]
BBC_TEAMS = [
    "arsenal", "aston-villa", "afc-bournemouth", "brentford", "brighton-and-hove-albion",
    "burnley", "chelsea", "crystal-palace", "everton", "fulham", "leeds-united",
    "liverpool", "manchester-city", "manchester-united", "newcastle-united",
    "nottingham-forest", "sunderland", "tottenham-hotspur", "west-ham-united",
    "wolverhampton-wanderers", "leicester-city", "southampton", "ipswich-town",
    "celtic", "rangers", "aberdeen", "heart-of-midlothian", "hibernian",
]
BBC_SECTIONS = [
    "football", "football/gossip", "football/premier-league", "football/championship",
    "football/scottish", "football/champions-league", "football/european",
    "football/womens", "football/fa-cup",
]

REACH_CLUBS = [  # Reach plc "all-about" topic slugs (Mirror network)
    "arsenal-fc", "chelsea-fc", "liverpool-fc", "manchester-united-fc", "manchester-city-fc",
    "tottenham-hotspur-fc", "newcastle-united-fc", "aston-villa-fc", "everton-fc",
    "west-ham-united-fc", "celtic-fc", "rangers-fc",
]

# Sites whose robots.txt disallows generic agents on "/" (e.g. talkSPORT,
# Football365, TEAMtalk, The Sun, The Times) are deliberately not listed, and
# every feed is still checked against robots.txt at run time.
RSS_FEEDS: list[tuple[str, str]] = (
    [("guardian", f"https://www.theguardian.com/{t}/rss") for t in GUARDIAN_TAGS]
    + [("bbc", f"https://feeds.bbci.co.uk/sport/{s}/rss.xml") for s in BBC_SECTIONS]
    + [("bbc", f"https://feeds.bbci.co.uk/sport/football/teams/{t}/rss.xml") for t in BBC_TEAMS]
    # Sky Sports numeric feed ids (11095 = football news, 12040 = transfer news,
    # 116xx = club feeds); ids that do not exist simply return nothing.
    + [("skysports", f"https://www.skysports.com/rss/{i}") for i in
       (11095, 12040, 11661, 11667, 11668, 11669, 11670, 11671, 11672, 11675, 11678,
        11679, 11680, 11683, 11686, 11688, 11781, 11827, 12006, 20530)]
    + [("dailymail", f"https://www.dailymail.co.uk/sport/teampages/{t}.rss") for t in BBC_TEAMS[:20]]
    + [("mirror", f"https://www.mirror.co.uk/all-about/{c}?service=rss") for c in REACH_CLUBS]
    + [
        ("espn", "https://www.espn.com/espn/rss/soccer/news"),
        ("espn", "https://www.espn.com/espn/rss/soccer/transfers"),
        ("mirror", "https://www.mirror.co.uk/sport/football/transfer-news/?service=rss"),
        ("mirror", "https://www.mirror.co.uk/sport/football/news/?service=rss"),
        ("mirror", "https://www.mirror.co.uk/sport/football/?service=rss"),
        ("footballlondon", "https://www.football.london/?service=rss"),
        ("footballlondon", "https://www.football.london/arsenal-fc/?service=rss"),
        ("footballlondon", "https://www.football.london/chelsea-fc/?service=rss"),
        ("footballlondon", "https://www.football.london/tottenham-hotspur-fc/?service=rss"),
        ("men", "https://www.manchestereveningnews.co.uk/sport/football/transfer-news/?service=rss"),
        ("men", "https://www.manchestereveningnews.co.uk/sport/football/football-news/?service=rss"),
        ("liverpoolecho", "https://www.liverpoolecho.co.uk/sport/football/transfer-news/?service=rss"),
        ("chroniclelive", "https://www.chroniclelive.co.uk/sport/football/transfer-news/?service=rss"),
        ("dailymail", "https://www.dailymail.co.uk/sport/football/index.rss"),
        ("dailymail", "https://www.dailymail.co.uk/sport/transfernews/index.rss"),
        ("90min", "https://www.90min.com/posts.rss"),
        ("fourfourtwo", "https://www.fourfourtwo.com/feeds/all"),
        ("sportsmole", "https://www.sportsmole.co.uk/football/rss.xml"),
        ("standard", "https://www.standard.co.uk/sport/football/rss"),
        ("givemesport", "https://www.givemesport.com/feed/"),
        ("caughtoffside", "https://www.caughtoffside.com/feed/"),
    ]
)

# WordPress feeds expose older items with ?paged=N (allowed by the site's
# robots.txt). Sampling every few pages reaches back to the summer 2026 window,
# which is where most completed and collapsed deals are.
PAGED_FEEDS: list[tuple[str, str, range]] = [
    ("caughtoffside", "https://www.caughtoffside.com/feed/?paged={page}", range(2, 601, 4)),
]

FOOTBALL_DOMAINS = [
    "theguardian.com", "bbc.co.uk", "skysports.com", "espn.com", "goal.com",
    "independent.co.uk", "mirror.co.uk", "dailymail.co.uk", "talksport.com",
    "football365.com", "90min.com", "teamtalk.com", "football.london",
    "manchestereveningnews.co.uk", "liverpoolecho.co.uk", "standard.co.uk",
    "telegraph.co.uk", "thesun.co.uk", "dailystar.co.uk", "express.co.uk",
    "fourfourtwo.com", "si.com", "cbssports.com", "nbcsports.com",
]


def _domain_group(domains: list[str]) -> str:
    return "(" + " OR ".join(f"domainis:{d}" for d in domains) + ")"


# GDELT rejects long queries ("too short or too long"), so groups stay small.
DOMAIN_GROUPS = [
    _domain_group(["theguardian.com", "bbc.co.uk", "skysports.com", "espn.com"]),
    _domain_group(["independent.co.uk", "mirror.co.uk", "dailymail.co.uk", "goal.com"]),
]

# Phrases grouped by the class they are most likely to produce (a hint only:
# the real labels come later from LLM pre-labelling + manual checking).
GDELT_PHRASES = {
    "rumour": [
        '"transfer talks"', '"set to join"', '"in talks"', '"eyeing move"',
        '"transfer target"', '"keen on"', '"monitoring"', '"opening bid"',
        '"personal terms"', '"loan move"', '"closing in on"', '"medical"',
        '"swap deal"', '"release clause"', '"transfer interest"',
    ],
    "confirmed": [
        '"completes move"', '"signs for"', '"completes transfer"', '"joins on loan"',
        '"seals move"', '"completes loan"', '"signs new contract"', '"confirm signing"',
        '"seals transfer"', '"joins from"', '"signs contract"', '"agree fee"',
        '"completes switch"', '"unveiled"', '"permanent deal"',
    ],
    "denied_collapsed": [
        '"deal collapses"', '"talks break down"', '"move off"', '"rejects move"',
        '"bid rejected"', '"deal collapsed"', '"pulls out"', '"turns down"',
        '"move collapses"', '"no intention of selling"', '"not for sale"',
        '"rejected bid"', '"denies"', '"transfer collapses"', '"walk away"',
        '"move collapsed"', '"failed medical"', '"rule out"', '"ruled out a move"',
        '"rejects offer"', '"snub"', '"talks stall"', '"blocks move"',
        '"no plans to sell"', '"rejected approach"', '"transfer denied"',
        '"deal off"', '"stays put"', '"rebuffed"', '"dismisses"',
    ],
    "not_transfer": [
        '"match report"', 'injury', '"manager sacked"', '"player ratings"',
        '"press conference"', '"red card"', '"hat-trick"', 'penalty', '"VAR decision"',
        '"Premier League table"', 'stadium', '"Champions League" draw', 'fans',
        'referee', '"clean sheet"',
    ],
}
TIMESPAN = "12months"


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
SUFFIX_PATTERNS = [
    r"\s*\|\s*Football News\s*\|\s*Sky Sports\s*$",
    r"\s*\|\s*[^|]{0,40}\|\s*Sky Sports\s*$",
    r"\s*[|\-–—]\s*Sky Sports\s*$",
    r"\s*[|\-–—]\s*BBC (Sport|News)\s*$",
    r"\s*[|\-–—]\s*(The )?Guardian\s*$",
    r"\s*\|\s*[^|]{0,40}\s*\|\s*The Guardian\s*$",
    r"\s*[|\-–—]\s*ESPN(\s*FC)?\s*$",
    r"\s*[|\-–—]\s*(The )?Independent\s*$",
    r"\s*[|\-–—]\s*(Daily Mail Online|Mail Online|Daily Mail)\s*$",
    r"\s*[|\-–—]\s*(Mirror Online|Mirror|talkSPORT|Football365|TEAMtalk|90min|Goal(\.com)?)\s*$",
    r"\s*[|\-–—]\s*(Evening Standard|The Sun|Daily Star|Express\.co\.uk|Manchester Evening News|Liverpool Echo|football\.london)\s*$",
]
SUFFIX_RE = [re.compile(p, re.IGNORECASE) for p in SUFFIX_PATTERNS]
BYLINE_RE = re.compile(r"\s+\|\s+(?:[A-Z][\w'.-]+)(?:\s+(?:[A-Z][\w'.-]+|and|de|van|da|von)){0,4}\s*$")

# Cue words for the two rare classes. Used only to keep these headlines when
# the output is capped (--max-rows); they are NOT labels.
RARE_CLASS_CUES = re.compile(
    r"\b(complete[sd]?|sign(s|ed)|joins?|joined|seal(s|ed)?|unveil(s|ed)?|confirm(s|ed)|"
    r"official|done deal|here we go|agree(s|d)? (a )?fee|permanent|loan (move|deal) (agreed|completed)|"
    r"collaps(e|es|ed)|break(s)? down|broke down|reject(s|ed)?|turn(s|ed)? down|snub(s|bed)?|"
    r"pull(s|ed)? out|den(y|ies|ied)|rule(s|d)? out|not for sale|stays?|stay put|stays put|"
    r"off\b|block(s|ed)|walk(s|ed)? away|rebuff(s|ed)?|dismiss(es|ed)?|U-turn|hijack(ed)?|"
    r"fail(s|ed)|scrapped|abandon(s|ed)?|no intention|no plans|shut(s)? down|refuse(s|d)?)\b",
    re.IGNORECASE,
)

FOOTBALL_WORDS = re.compile(
    r"\b(football|soccer|transfer|loan|sign(s|ed|ing)?|striker|midfielder|defender|"
    r"goalkeeper|keeper|winger|forward|full-back|centre-back|manager|boss|coach|"
    r"premier league|la liga|serie a|bundesliga|ligue 1|champions league|europa|"
    r"fa cup|carabao|uefa|fifa|world cup|euro|epl|efl|championship|mls|"
    r"club|squad|kit|derby|goal|goals|penalty|var|referee|fixture|stadium|"
    r"arsenal|chelsea|liverpool|man utd|man city|manchester|tottenham|spurs|"
    r"newcastle|villa|everton|west ham|fulham|brentford|brighton|palace|wolves|"
    r"forest|bournemouth|leeds|sunderland|burnley|leicester|southampton|ipswich|"
    r"celtic|rangers|barcelona|barca|real madrid|atletico|bayern|dortmund|juventus|"
    r"juve|milan|inter|napoli|roma|psg|ajax|benfica|porto|sporting|saudi pro)\b",
    re.IGNORECASE,
)
# Obvious non-football sports that share vocabulary with football.
OTHER_SPORT = re.compile(
    r"\b(nfl|nba|mlb|nhl|rugby|cricket|tennis|golf|f1|formula one|boxing|ufc|"
    r"quarterback|touchdown|wicket|grand prix|super bowl|ashes|six nations|"
    r"wrexham ladies)\b",
    re.IGNORECASE,
)


def clean_headline(raw: str) -> str:
    text = html.unescape(html.unescape(raw or ""))
    text = re.sub(r"<[^>]+>", " ", text)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("‘", "'").replace("’", "'")
    text = text.replace("“", '"').replace("”", '"')
    text = re.sub(r"\s+", " ", text).strip()
    for rx in SUFFIX_RE:
        text = rx.sub("", text)
    # GDELT artefacts: "Chelsea ' s new signing" / "deal , says boss"
    text = re.sub(r"\s+'\s*(s|re|ve|ll|d|t)\b", r"'\1", text)
    text = re.sub(r"\s+([,.;:!?%])", r"\1", text)
    text = re.sub(r"\s+-\s+$", "", text)
    # Guardian-style author bylines: "Headline text | Jonathan Wilson"
    text = BYLINE_RE.sub("", text)
    return text.strip(" -|")


def dedup_key(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def looks_english(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    ascii_ratio = sum(c.isascii() for c in letters) / len(letters)
    return ascii_ratio >= 0.97


def is_football(text: str, source: str) -> bool:
    if OTHER_SPORT.search(text):
        return False
    # RSS feeds used here are football-only sections; GDELT is filtered by keyword.
    if source != "gdelt":
        return True
    return bool(FOOTBALL_WORDS.search(text))


# --------------------------------------------------------------------------- #
# Fetchers
# --------------------------------------------------------------------------- #
def _iso(dt: datetime | None) -> str:
    return dt.astimezone(timezone.utc).date().isoformat() if dt else ""


class RobotsCache:
    """Checks robots.txt once per host before any feed request."""

    def __init__(self, session: requests.Session):
        self.session = session
        self.parsers: dict[str, urllib.robotparser.RobotFileParser | None] = {}

    def allowed(self, url: str) -> bool:
        parts = urlsplit(url)
        host = f"{parts.scheme}://{parts.netloc}"
        if host not in self.parsers:
            parser = urllib.robotparser.RobotFileParser()
            try:
                resp = self.session.get(f"{host}/robots.txt", timeout=15)
                if resp.status_code >= 400:
                    parser.allow_all = True
                else:
                    parser.parse(resp.text.splitlines())
            except requests.RequestException:
                parser = None  # robots.txt unreachable: be conservative
            self.parsers[host] = parser
        parser = self.parsers[host]
        return bool(parser and parser.can_fetch(USER_AGENT, url))


def fetch_rss(session: requests.Session, paged: bool = True) -> list[dict]:
    rows: list[dict] = []
    seen_urls: set[str] = set()
    robots = RobotsCache(session)
    feeds = list(RSS_FEEDS)
    if paged:
        feeds += [(src, tpl.format(page=p)) for src, tpl, pages in PAGED_FEEDS for p in pages]
    for source, url in feeds:
        if url in seen_urls:
            continue
        seen_urls.add(url)
        if not robots.allowed(url):
            print(f"  [rss] {url}: disallowed by robots.txt, skipped", file=sys.stderr)
            continue
        try:
            resp = session.get(url, timeout=20)
        except requests.RequestException as exc:
            print(f"  [rss] {url}: {exc}", file=sys.stderr)
            time.sleep(RSS_DELAY)
            continue
        if resp.status_code != 200:
            print(f"  [rss] {url}: HTTP {resp.status_code}", file=sys.stderr)
            time.sleep(RSS_DELAY)
            continue
        feed = feedparser.parse(resp.content)
        n = 0
        for entry in feed.entries:
            published = ""
            for key in ("published", "updated"):
                if entry.get(key):
                    try:
                        published = _iso(parsedate_to_datetime(entry[key]))
                    except (TypeError, ValueError):
                        parsed = entry.get(f"{key}_parsed")
                        if parsed:
                            published = time.strftime("%Y-%m-%d", parsed)
                    break
            rows.append({
                "headline": entry.get("title", ""),
                "url": entry.get("link", ""),
                "source": source,
                "published": published,
            })
            n += 1
        print(f"  [rss] {source:14s} {n:4d}  {url}")
        time.sleep(RSS_DELAY)
    return rows


class GdeltUnavailable(RuntimeError):
    """Raised when GDELT keeps refusing a query after all retries."""


class GdeltClient:
    def __init__(self, session: requests.Session, refresh: bool = False):
        self.session = session
        self.refresh = refresh
        self.last_call = 0.0
        CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def _wait(self) -> None:
        delta = time.monotonic() - self.last_call
        if delta < GDELT_MIN_INTERVAL:
            time.sleep(GDELT_MIN_INTERVAL - delta)

    def search(self, query: str, timespan: str, maxrecords: int = 250) -> list[dict]:
        key = hashlib.sha1(f"{query}|{timespan}|{maxrecords}".encode()).hexdigest()[:16]
        cache = CACHE_DIR / f"{key}.json"
        if cache.exists() and not self.refresh:
            return json.loads(cache.read_text(encoding="utf-8"))["articles"]
        url = (f"{GDELT_URL}?query={quote(query)}&mode=artlist&format=json"
               f"&maxrecords={maxrecords}&sourcelang=english&timespan={timespan}&sort=datedesc")
        backoff = 15.0
        for _attempt in range(4):
            self._wait()
            try:
                resp = self.session.get(url, timeout=60)
            except requests.RequestException as exc:
                print(f"  [gdelt] network error ({exc}); retry in {backoff:.0f}s", file=sys.stderr)
                self.last_call = time.monotonic()
                time.sleep(backoff)
                backoff *= 2
                continue
            self.last_call = time.monotonic()
            body = resp.text.strip()
            if resp.status_code == 429 or body.startswith("Please limit"):
                print(f"  [gdelt] rate limited; retry in {backoff:.0f}s", file=sys.stderr)
                time.sleep(backoff)
                backoff = min(backoff * 2, 120)
                continue
            if resp.status_code != 200:
                print(f"  [gdelt] HTTP {resp.status_code} for {query!r}", file=sys.stderr)
                return []
            try:
                data = json.loads(body) if body else {}
            except json.JSONDecodeError:
                # GDELT answers plain text for malformed queries (e.g. phrase too short).
                print(f"  [gdelt] non-JSON answer for {query!r}: {body[:100]}", file=sys.stderr)
                return []
            articles = data.get("articles", [])
            cache.write_text(json.dumps({"query": query, "timespan": timespan,
                                         "articles": articles}), encoding="utf-8")
            return articles
        raise GdeltUnavailable(query)


def gdelt_queries() -> list[tuple[str, str, str]]:
    """(hint_class, query, timespan) triples, rarest classes first."""
    out = []
    for hint in ("denied_collapsed", "confirmed", "rumour", "not_transfer"):
        for phrase in GDELT_PHRASES[hint]:
            # keyword variant over all English news + two domain-restricted variants
            extra = "football" if hint != "not_transfer" else '"Premier League"'
            out.append((hint, f"{phrase} {extra}", TIMESPAN))
            for group in DOMAIN_GROUPS:
                out.append((hint, f"{phrase} {group}", TIMESPAN))
    return out


def fetch_gdelt(session: requests.Session, refresh: bool, limit: int | None) -> list[dict]:
    client = GdeltClient(session, refresh=refresh)
    rows: list[dict] = []
    queries = gdelt_queries()
    if limit:
        queries = queries[:limit]
    failures = 0
    for i, (hint, query, span) in enumerate(queries, 1):
        try:
            articles = client.search(query, span)
            failures = 0
        except GdeltUnavailable:
            failures += 1
            print(f"  [gdelt] giving up on {query[:60]!r}", file=sys.stderr)
            if failures >= 3:
                print("  [gdelt] API keeps rate-limiting this IP; stopping GDELT "
                      "(cached answers are kept, rerun later to resume)", file=sys.stderr)
                break
            continue
        for art in articles:
            if art.get("language", "English") != "English":
                continue
            seen = art.get("seendate", "")
            published = f"{seen[:4]}-{seen[4:6]}-{seen[6:8]}" if len(seen) >= 8 else ""
            rows.append({
                "headline": art.get("title", ""),
                "url": art.get("url", ""),
                "source": "gdelt",
                "published": published,
            })
        print(f"  [gdelt] {i:3d}/{len(queries)} {hint:16s} {len(articles):4d}  {query[:70]}")
    return rows


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def clean_rows(rows: list[dict]) -> list[dict]:
    kept: list[dict] = []
    keys: set[str] = set()
    urls: set[str] = set()
    for row in rows:
        headline = clean_headline(row["headline"])
        url = (row["url"] or "").strip()
        if not headline or not url:
            continue
        if len(headline.split()) < 4:
            continue
        if not looks_english(headline):
            continue
        if not is_football(headline, row["source"]):
            continue
        key = dedup_key(headline)
        if key in keys or url in urls:
            continue
        keys.add(key)
        urls.add(url)
        kept.append({**row, "headline": headline, "url": url})
    return kept


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--no-gdelt", action="store_true", help="skip the GDELT API")
    parser.add_argument("--no-rss", action="store_true", help="skip RSS feeds")
    parser.add_argument("--refresh", action="store_true", help="ignore the GDELT cache")
    parser.add_argument("--gdelt-limit", type=int, default=None, help="max GDELT queries")
    parser.add_argument("--no-paged", action="store_true", help="skip paged (older) feed pages")
    parser.add_argument("--max-rows", type=int, default=3000,
                        help="cap on output rows; headlines with confirmed/collapsed cue "
                             "words are kept first, the rest is sampled (seed 42)")
    parser.add_argument("--out", type=Path, default=OUT_CSV)
    args = parser.parse_args(argv)

    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT

    rows: list[dict] = []
    RSS_SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    if not args.no_rss:
        print("Fetching RSS feeds ...")
        fresh = fetch_rss(session, paged=not args.no_paged)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        snap = RSS_SNAPSHOT_DIR / f"rss_{stamp}.jsonl"
        snap.write_text("".join(json.dumps(r) + "\n" for r in fresh), encoding="utf-8")
    # RSS feeds only show recent items, so every run keeps a snapshot and all
    # snapshots are merged: rerunning the script over time grows the pool.
    for snap in sorted(RSS_SNAPSHOT_DIR.glob("rss_*.jsonl")):
        rows += [json.loads(line) for line in snap.read_text(encoding="utf-8").splitlines() if line]
    if not args.no_gdelt:
        print("Querying GDELT DOC 2.0 ...")
        rows += fetch_gdelt(session, args.refresh, args.gdelt_limit)

    kept = clean_rows(rows)
    rng = random.Random(SEED)
    if args.max_rows and len(kept) > args.max_rows:
        cued = [r for r in kept if RARE_CLASS_CUES.search(r["headline"])]
        other = [r for r in kept if not RARE_CLASS_CUES.search(r["headline"])]
        rng.shuffle(cued)
        rng.shuffle(other)
        cued = cued[: max(args.max_rows * 2 // 3, args.max_rows - len(other))]
        kept = cued + other[: args.max_rows - len(cued)]
    rng.shuffle(kept)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["id", "headline", "url", "source", "published"])
        writer.writeheader()
        for i, row in enumerate(kept, 1):
            writer.writerow({"id": f"h{i:04d}", **row})

    counts: dict[str, int] = {}
    for row in kept:
        counts[row["source"]] = counts.get(row["source"], 0) + 1
    print(f"\nRaw rows: {len(rows)}  kept: {len(kept)}  -> {args.out}")
    for src, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {src:14s} {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
