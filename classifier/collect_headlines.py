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
    python -m classifier.collect_headlines --targeted   # APPEND oversampled transfer
                                                        # stories (archived RSS, 2023-25)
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


# --------------------------------------------------------------------------- #
# Targeted mode (--targeted): archived RSS from past transfer windows
# --------------------------------------------------------------------------- #
# The RSS/GDELT pool is collected in December, outside any transfer window, so
# it is mostly match news: the rare classes (confirmed, denied_collapsed) end up
# with only a dozen examples each. Targeted mode deliberately OVERSAMPLES
# transfer stories: it reads Internet Archive (Wayback Machine) snapshots of
# football RSS feeds taken during the 2023-2025 transfer windows (June-September
# and January) and keeps only headlines matching a cue for one of three buckets
# (likely confirmed / likely denied_collapsed / likely rumour), up to a quota
# per bucket. The bucket is a collection aid, NOT a label: every row is
# labelled afterwards like any other. Because the class mix of these rows is
# engineered, they must not be used to estimate the natural class distribution
# of transfer news (``source`` ends in ``_archive`` to tell them apart).
# New rows are APPENDED to raw.csv with ids continuing after the last one, so
# existing labels (joined on id/url) stay valid.
#
# Note: the Guardian Open Platform public "test" key now answers 401, and
# theguardian.com's robots.txt forbids reuse for machine-learning purposes, so
# Guardian pages are not used here.
WAYBACK_CDX = "https://web.archive.org/cdx/search/cdx"
WAYBACK_DELAY = 1.0                  # polite: <= 1 request per second
ARCHIVE_CACHE_DIR = OUT_DIR / "cache" / "wayback"
ARCHIVE_FEEDS = [
    ("bbc_archive", "feeds.bbci.co.uk/sport/football/rss.xml"),
    ("bbc_archive", "feeds.bbci.co.uk/sport/football/premier-league/rss.xml"),
    ("skysports_archive", "www.skysports.com/rss/12040"),
    ("dailymail_archive", "www.dailymail.co.uk/sport/football/index.rss"),
]
TARGETED_FROM, TARGETED_TO = "20230601", "20250930"
WINDOW_MONTHS = {"01", "02", "06", "07", "08", "09"}
TARGETED_BUCKETS: dict[str, dict] = {
    "confirmed": {
        "target": 220,
        "cue": r"\b(complete[sd]?|signs?|signed|joins?|joined|seal(s|ed)?|unveil(s|ed)?|"
               r"agree(s|d)? to join|land(s|ed)?|snap(s|ped)? up|capture[sd]?|re-?sign(s|ed)?|"
               r"move to|loan move|permanent deal|new contract|extends?)\b",
    },
    "denied_collapsed": {
        "target": 200,
        "cue": r"\b(collaps\w*|breaks? down|broke down|off\b|pull(s|ed)? out|reject\w*|den(y|ies|ied)|"
               r"u-turn|fail(s|ed)? medical|turn(s|ed)? down|snub\w*|rule[sd]? out|"
               r"not for sale|walk(s|ed)? away|block(s|ed)?|abandon\w*|scupper\w*|"
               r"won't|will not|refuse[sd]?|knock(s|ed)? back|rebuff\w*|stay(s|ing)? at|"
               r"to stay|commits? future|no intention|not leaving|not be sold|dismiss(es|ed)? talk)",
    },
    "rumour": {
        "target": 180,
        "cue": r"\b(talks|close to|closing in|agree(s|d)? fee|bid|target\w*|interest(ed)?|eye(s|ing)?|"
               r"weigh\w*|set to|consider\w*|track\w*|enquir\w*|linked|want(s|ed)?|approach\w*|"
               r"offer\w*|move for|pursu\w*|chase|keen|in line|gossip)\b",
    },
}
# live blogs, round-ups and other multi-story pages are not single headlines
TARGETED_EXCLUDE = re.compile(
    r"as it happened|\blive\b|rumour mill|transfer news|deadline day|roundup|round-up|"
    r"talking points|quiz|podcast|ins and outs|every deal|all the deals|ranked|"
    r"\bwomen'?s\b|\bwsl\b",
    re.IGNORECASE,
)


def _archive_get(session: requests.Session, url: str, params: dict | None = None) -> str:
    ARCHIVE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1((url + json.dumps(params or {}, sort_keys=True)).encode()).hexdigest()[:16]
    path = ARCHIVE_CACHE_DIR / f"{key}.txt"
    if path.exists():
        return path.read_text(encoding="utf-8")
    time.sleep(WAYBACK_DELAY)
    for attempt in range(3):
        try:
            resp = session.get(url, params=params, timeout=40)
            if resp.status_code == 429:
                time.sleep(10 * (attempt + 1))
                continue
            resp.raise_for_status()
            path.write_text(resp.text, encoding="utf-8")
            return resp.text
        except requests.RequestException as exc:
            print(f"  ! wayback {url[:80]}: {exc}")
            time.sleep(3)
    return ""


def _archive_snapshots(session: requests.Session, feed: str, per_month: int) -> list[str]:
    text = _archive_get(session, WAYBACK_CDX, {
        "url": feed, "from": TARGETED_FROM, "to": TARGETED_TO, "output": "json",
        "filter": "statuscode:200", "collapse": "timestamp:8"})
    try:
        rows = json.loads(text)[1:] if text else []
    except ValueError:
        return []
    by_month: dict[str, list[str]] = {}
    for row in rows:
        ts = row[1]
        if ts[4:6] in WINDOW_MONTHS:
            by_month.setdefault(ts[:6], []).append(ts)
    picked: list[str] = []
    for stamps in by_month.values():   # spread evenly over each window month
        step = max(1, len(stamps) // per_month)
        picked += stamps[::step][:per_month]
    return picked


def fetch_archive_targeted(session: requests.Session, existing: list[dict],
                           per_month: int = 6, max_snapshots: int = 400) -> list[dict]:
    """Fill the ``TARGETED_BUCKETS`` quotas from archived transfer-window feeds.

    A headline goes to the first bucket whose cue matches (denied_collapsed is
    tested first, then confirmed, then rumour: "deal collapses" must not count
    as a signing). Live blogs/round-ups, headlines under 4 words, non-football
    items and anything already in ``existing`` (normalised text or URL) are
    skipped.
    """
    keys = {dedup_key(r["headline"]) for r in existing}
    urls = {r["url"].split("?")[0] for r in existing}
    order = ["denied_collapsed", "confirmed", "rumour"]
    cues = {b: re.compile(TARGETED_BUCKETS[b]["cue"], re.IGNORECASE) for b in order}
    got = {b: [] for b in order}
    rng = random.Random(SEED)
    jobs = [(src, feed, ts) for src, feed in ARCHIVE_FEEDS
            for ts in _archive_snapshots(session, feed, per_month)]
    rng.shuffle(jobs)
    for n, (source, feed, ts) in enumerate(jobs[:max_snapshots], 1):
        if all(len(got[b]) >= TARGETED_BUCKETS[b]["target"] for b in order):
            break
        xml = _archive_get(session, f"https://web.archive.org/web/{ts}id_/https://{feed}")
        for entry in feedparser.parse(xml).entries:
            head = clean_headline(entry.get("title", ""))
            url = (entry.get("link") or "").split("?")[0]
            if not url or len(head.split()) < 4 or TARGETED_EXCLUDE.search(head):
                continue
            if not looks_english(head) or not is_football(head, source):
                continue
            k = dedup_key(head)
            if k in keys or url in urls:
                continue
            bucket = next((b for b in order if cues[b].search(head)), None)
            if bucket is None or len(got[bucket]) >= TARGETED_BUCKETS[bucket]["target"]:
                continue
            keys.add(k)
            urls.add(url)
            got[bucket].append({"headline": head, "url": url, "source": source,
                                "published": f"{ts[:4]}-{ts[4:6]}-{ts[6:8]}",
                                "_bucket": bucket})
        if n % 20 == 0:
            print(f"  {n} snapshots: " + ", ".join(f"{b}={len(got[b])}" for b in order))
    for b in order:
        print(f"  {b:17s} {len(got[b])}/{TARGETED_BUCKETS[b]['target']}")
    picked = [row for b in order for row in got[b]]
    rng.shuffle(picked)
    return picked


# --denied-focus: only the rare "denied_collapsed" class, with STRICT cues
# (a collapse / rejection / denial / player staying), from more feeds and more
# snapshot dates. Same rules otherwise (dedupe vs raw.csv, live blogs out).
DENIED_FEEDS = ARCHIVE_FEEDS + [
    ("skysports_archive", "www.skysports.com/rss/11095"),
    ("skysports_archive", "www.skysports.com/rss/12691"),
    ("dailymail_archive", "www.dailymail.co.uk/sport/transfernews/index.rss"),
    ("bbc_archive", "feeds.bbci.co.uk/sport/football/gossip/rss.xml"),
]
DENIED_STRICT_CUE = re.compile(
    r"\b(collaps\w*|breaks? down|broke(n)? down|talks (are )?off|deal (is )?off|move (is )?off|"
    r"transfer (is )?off|pull(s|ed|ing)? out|walk(s|ed|ing)? away|reject\w*|turn(s|ed|ing)? down|"
    r"snub\w*|u-turn|block(s|ed|ing)?|fail(s|ed)? (a |his )?medical|stay(s|ing)? at|"
    r"not for sale|no intention of leaving|hijack\w*)\b",
    re.IGNORECASE,
)
DENIED_DENY_CUE = re.compile(r"\bden(y|ies|ied|ying)\b", re.IGNORECASE)
DENIED_CONTEXT = re.compile(r"\b(transfer|move|bid|deal|talks|interest|offer|exit|switch)\b",
                            re.IGNORECASE)


def is_strict_denied(head: str) -> bool:
    if DENIED_STRICT_CUE.search(head):
        return True
    return bool(DENIED_DENY_CUE.search(head) and DENIED_CONTEXT.search(head))


def fetch_archive_denied(session: requests.Session, existing: list[dict], target: int = 250,
                         per_month: int = 12, budget_s: float = 420.0) -> list[dict]:
    """Collect up to ``target`` new headlines matching the strict denied cues.

    Cached snapshots are read first (free), then new ones are fetched at
    <= 1 req/s until the target or the time budget is reached.
    """
    keys = {dedup_key(r["headline"]) for r in existing}
    urls = {r["url"].split("?")[0] for r in existing}
    got: list[dict] = []
    rng = random.Random(SEED)
    jobs = [(src, feed, ts) for src, feed in DENIED_FEEDS
            for ts in _archive_snapshots(session, feed, per_month)]
    rng.shuffle(jobs)

    def cached(feed: str, ts: str) -> bool:
        url = f"https://web.archive.org/web/{ts}id_/https://{feed}"
        key = hashlib.sha1((url + json.dumps({}, sort_keys=True)).encode()).hexdigest()[:16]
        return (ARCHIVE_CACHE_DIR / f"{key}.txt").exists()

    jobs.sort(key=lambda j: not cached(j[1], j[2]))   # cached snapshots first
    start = time.time()
    for n, (source, feed, ts) in enumerate(jobs, 1):
        if len(got) >= target or time.time() - start > budget_s:
            break
        xml = _archive_get(session, f"https://web.archive.org/web/{ts}id_/https://{feed}")
        for entry in feedparser.parse(xml).entries:
            head = clean_headline(entry.get("title", ""))
            url = (entry.get("link") or "").split("?")[0]
            if not url or "/live/" in url or len(head.split()) < 4 or TARGETED_EXCLUDE.search(head):
                continue
            if not looks_english(head) or not is_football(head, source):
                continue
            if not is_strict_denied(head):
                continue
            k = dedup_key(head)
            if k in keys or url in urls:
                continue
            keys.add(k)
            urls.add(url)
            got.append({"headline": head, "url": url, "source": source,
                        "published": f"{ts[:4]}-{ts[4:6]}-{ts[6:8]}"})
            if len(got) >= target:
                break
        if n % 20 == 0:
            print(f"  {n} snapshots: denied={len(got)} ({time.time() - start:.0f}s)", flush=True)
    print(f"  denied_collapsed (strict) {len(got)}/{target}")
    return got


def append_targeted(out: Path, denied_focus: bool = False) -> int:
    """Append targeted rows to ``out`` with ids continuing the sequence."""
    with out.open(newline="", encoding="utf-8") as fh:
        existing = list(csv.DictReader(fh))
    last = max((int(r["id"][1:]) for r in existing), default=0)
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    print("Targeted mode: archived RSS from the 2023-2025 transfer windows ...")
    if denied_focus:
        new = fetch_archive_denied(session, existing)
    else:
        new = fetch_archive_targeted(session, existing)
    with out.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["id", "headline", "url", "source", "published"],
                                extrasaction="ignore")
        for i, row in enumerate(new, last + 1):
            writer.writerow({"id": f"h{i:04d}", **row})
    print(f"Appended {len(new)} rows (h{last + 1:04d}-h{last + len(new):04d}) -> {out}")
    return 0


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
    parser.add_argument("--targeted", action="store_true",
                        help="APPEND headlines from archived RSS snapshots of past transfer "
                             "windows (oversamples confirmed/collapsed/rumour stories on purpose)")
    parser.add_argument("--denied-focus", action="store_true",
                        help="with --targeted: only collect headlines with strict "
                             "denied/collapsed cues (rare class), from more feeds/dates")
    args = parser.parse_args(argv)
    if args.targeted:
        return append_targeted(args.out, denied_focus=args.denied_focus)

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
