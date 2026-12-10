"""Import press articles and extract transfer rumours.

Run with `python -m scripts.import_articles` (default feeds) or
`python -m scripts.import_articles --feed https://www.theguardian.com/football/transfer-window/rss --max 20`.
It spends LLM credit (one small-model call per new article): articles already in the graph are skipped.

Headline pre-filter (on by default, `HEADLINE_FILTER=0` or `--no-headline-filter` to turn it off): before the LLM
reads a new article, the fine-tuned headline classifier (`classifier.predict`) labels its headline; headlines labelled
`not_transfer` with probability >= `--headline-threshold` (env `HEADLINE_FILTER_THRESHOLD`, default 0.5) are skipped,
which saves one LLM call each. The predicted label is stored on the `Article` (`headline_label`, `headline_score`) and
on new `Rumour` nodes (`headline_label`). If the classifier cannot be loaded, the import runs without the filter.
"""

import argparse
import logging
import os
from typing import Any, Callable

from app.config import get_settings
from app.database.neo4j import Neo4jClient
from app.models.rumours import ImportRequest
from app.services.rumours import DEFAULT_HEADLINE_THRESHOLD, RumourService

logger = logging.getLogger(__name__)
FALSE_VALUES = {"0", "false", "no", "off"}


def filter_enabled_by_env() -> bool:
    """`HEADLINE_FILTER` (default on): 0/false/no/off disables the headline pre-filter."""
    return os.getenv("HEADLINE_FILTER", "1").strip().lower() not in FALSE_VALUES


def threshold_from_env() -> float:
    """`HEADLINE_FILTER_THRESHOLD`, or the default when missing or not a number."""
    try:
        return float(os.getenv("HEADLINE_FILTER_THRESHOLD", DEFAULT_HEADLINE_THRESHOLD))
    except ValueError:
        return DEFAULT_HEADLINE_THRESHOLD


def load_headline_filter(loader: Callable[[], Any] | None = None) -> Callable[[list[str]], list[dict]] | None:
    """The classifier's `classify` function, or None (with a warning) when the model or its libraries are missing."""
    try:
        if loader is None:
            from classifier.predict import load_classifier  # pylint: disable=import-outside-toplevel

            loader = load_classifier
        return loader().classify
    except Exception as error:  # pylint: disable=broad-exception-caught  # no torch, Hub offline, no local model
        logger.warning(f"Headline classifier unavailable ({error}): importing without the headline filter.")
        return None


def configure(service: RumourService, enabled: bool, threshold: float,
              loader: Callable[[], Any] | None = None) -> RumourService:
    """Attach the headline filter to the service when enabled and loadable."""
    service.headline_threshold = threshold
    service.headline_filter = load_headline_filter(loader) if enabled else None
    return service


def filter_summary(stats: dict[str, Any]) -> str:
    """One line on what the headline filter did."""
    if stats.get("error"):
        return f"headline filter: failed ({stats['error']}), every new article sent to the LLM"
    if not stats.get("enabled"):
        return "headline filter: off"
    labels = ", ".join(f"{label}={count}" for label, count in sorted(stats.get("labels", {}).items()))
    return (f"headline filter: {stats['classified']} classified ({labels}), {stats['skipped']} not_transfer skipped, "
            f"LLM calls saved: {stats['llm_calls_saved']}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description="Import press articles and extract transfer rumours.")
    parser.add_argument("--feed", action="append", default=[], help="RSS/Atom or GDELT DOC URL (repeatable)")
    parser.add_argument("--max", type=int, default=50, help="Maximum number of articles to read (1-500)")
    parser.add_argument("--no-headline-filter", dest="headline_filter", action="store_false",
                        default=filter_enabled_by_env(),
                        help="Send every new article to the LLM (default: env HEADLINE_FILTER, on)")
    parser.add_argument("--headline-threshold", type=float, default=threshold_from_env(),
                        help="Skip a headline when P(not_transfer) >= this (default: env HEADLINE_FILTER_THRESHOLD "
                        f"or {DEFAULT_HEADLINE_THRESHOLD})")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Entry point of the article import."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    settings = get_settings()
    client = Neo4jClient(
        settings.neo4j_uri,
        (settings.neo4j_user, settings.neo4j_password),
        settings.neo4j_database,
        settings.neo4j_query_timeout_s,
    )
    try:
        if not client.ping():
            raise SystemExit(f"Neo4j unreachable at {settings.neo4j_uri}.")
        service = configure(RumourService(client), args.headline_filter, args.headline_threshold)
        report = service.import_articles(ImportRequest(feed_urls=args.feed, max_articles=args.max))
        print(", ".join(f"{name}: {value}" for name, value in report.model_dump().items()))
        print(filter_summary(service.filter_stats))
    finally:
        client.close()


if __name__ == "__main__":
    main()
