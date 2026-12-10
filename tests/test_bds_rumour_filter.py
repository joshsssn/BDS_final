"""Headline classifier as a pre-filter of the rumour extraction (no network, no model download, no Neo4j)."""

import logging

from app.llm.client import FakeChatModel
from app.models.rumours import ImportRequest
from app.services.rumours import RawArticle, RumourService
from scripts import import_articles

ARTICLES = [
    RawArticle(url="https://test-bds.example/1", title="Rovers in talks to sign Zorblat Quenterio",
               text="Rovers in talks to sign Zorblat Quenterio."),
    RawArticle(url="https://test-bds.example/2", title="Rovers 2-1 United: match report", text="A late winner."),
    RawArticle(url="https://test-bds.example/3", title="Rovers manager on injuries", text="Press conference."),
]
FAKE_LABELS = {
    "Rovers in talks to sign Zorblat Quenterio": ("rumour", 0.9),
    "Rovers 2-1 United: match report": ("not_transfer", 0.95),
    "Rovers manager on injuries": ("not_transfer", 0.4),  # below the threshold: kept
}


class RecordingClient:
    """Database stand-in: no article exists yet, writes are recorded."""

    def __init__(self):
        self.writes = []

    def read(self, _query, _params=None):
        """Nothing in the graph."""
        return []

    def write(self, _query, params=None):
        """Record the write."""
        self.writes.append(params)
        return []


class FakeClassifier:
    """Same contract as `classifier.predict.HeadlineClassifier.classify`."""

    def __init__(self):
        self.calls = []

    def classify(self, texts):
        """Label from FAKE_LABELS; the rest of the probability on `rumour`."""
        self.calls.append(list(texts))
        out = []
        for text in texts:
            label, score = FAKE_LABELS[text]
            scores = {"rumour": 0.0, "confirmed": 0.0, "denied_collapsed": 0.0, "not_transfer": 0.0}
            scores[label] = score
            if label != "rumour":
                scores["rumour"] = round(1 - score, 4)
            out.append({"label": label, "scores": scores})
        return out


def make_service(classifier=None):
    """Service with fake feed and fake LLM (no rumour found); `service.model.calls` lists the LLM calls."""
    service = RumourService(RecordingClient())
    service.fetcher = lambda url: list(ARTICLES)
    service.model = FakeChatModel()
    if classifier is not None:
        service.headline_filter = classifier.classify
    return service, service.model.calls


def test_without_filter_every_new_article_goes_to_the_llm():
    service, calls = make_service()
    report = service.import_articles(ImportRequest(feed_urls=["https://ok"]))
    assert len(calls) == 3 and report.articles_new == 3
    assert service.filter_stats["enabled"] is False
    assert all(write["headline_label"] is None for write in service.client.writes)


def test_not_transfer_headlines_skip_the_llm_and_are_counted(caplog):
    classifier = FakeClassifier()
    service, calls = make_service(classifier)
    with caplog.at_level(logging.INFO, logger="app.services.rumours"):
        report = service.import_articles(ImportRequest(feed_urls=["https://ok"]))
    assert classifier.calls == [[article.title for article in ARTICLES]]  # one batch for all new headlines
    assert len(calls) == 2 and report.articles_new == 2
    stored = {write["url"]: write for write in service.client.writes}
    assert "https://test-bds.example/2" not in stored  # skipped, not stored: retried by a later unfiltered import
    assert stored["https://test-bds.example/1"]["headline_label"] == "rumour"
    assert stored["https://test-bds.example/1"]["headline_score"] == 0.9
    assert stored["https://test-bds.example/3"]["headline_label"] == "not_transfer"  # under the threshold
    assert service.filter_stats == {"enabled": True, "classified": 3, "skipped": 1, "llm_calls_saved": 1,
                                    "labels": {"rumour": 1, "not_transfer": 2}}
    assert "1 LLM calls saved" in caplog.text
    assert "LLM calls saved: 1" in import_articles.filter_summary(service.filter_stats)


def test_threshold_is_configurable():
    service, calls = make_service(FakeClassifier())
    service.headline_threshold = 0.3
    service.import_articles(ImportRequest(feed_urls=["https://ok"]))
    assert len(calls) == 1 and service.filter_stats["skipped"] == 2


def test_rumours_keep_the_headline_label():
    service, _ = make_service(FakeClassifier())
    service.fetcher = lambda url: [ARTICLES[0]]
    service.model = FakeChatModel(script=[{"rumours": [{"player": "Zorblat Quenterio", "club": "Rovers",
                                                        "quote": "Rovers in talks to sign Zorblat Quenterio",
                                                        "confidence": 0.6}]}])
    service._resolve = lambda query, name, club=False: 7 if club else 11  # pylint: disable=protected-access
    report = service.import_articles(ImportRequest(feed_urls=["https://ok"]))
    assert report.rumours_created == 1
    rumour_write = service.client.writes[-1]
    assert rumour_write["headline_label"] == "rumour" and rumour_write["rows"][0]["player_id"] == 11


def test_a_failing_classifier_means_no_filtering(caplog):
    def broken(_texts):
        raise RuntimeError("CUDA out of memory")

    service, calls = make_service()
    service.headline_filter = broken
    with caplog.at_level(logging.WARNING, logger="app.services.rumours"):
        report = service.import_articles(ImportRequest(feed_urls=["https://ok"]))
    assert len(calls) == 3 and report.articles_new == 3
    assert service.filter_stats["enabled"] is False and "no filtering" in caplog.text


def test_script_falls_back_when_the_model_is_unavailable(caplog):
    def missing():
        raise OSError("could not load the headline classifier")

    with caplog.at_level(logging.WARNING, logger="scripts.import_articles"):
        service = import_articles.configure(RumourService(RecordingClient()), True, 0.5, loader=missing)
    assert service.headline_filter is None and "without the headline filter" in caplog.text


def test_script_attaches_the_classifier():
    classifier = FakeClassifier()
    service = import_articles.configure(RumourService(RecordingClient()), True, 0.7, loader=lambda: classifier)
    assert service.headline_filter.__self__ is classifier and service.headline_threshold == 0.7
    off = import_articles.configure(RumourService(RecordingClient()), False, 0.5, loader=lambda: classifier)
    assert off.headline_filter is None


def test_flags_and_environment(monkeypatch):
    monkeypatch.delenv("HEADLINE_FILTER", raising=False)
    monkeypatch.delenv("HEADLINE_FILTER_THRESHOLD", raising=False)
    args = import_articles.parse_args([])
    assert args.headline_filter is True and args.headline_threshold == 0.5
    assert import_articles.parse_args(["--no-headline-filter"]).headline_filter is False
    assert import_articles.parse_args(["--headline-threshold", "0.8"]).headline_threshold == 0.8
    monkeypatch.setenv("HEADLINE_FILTER", "0")
    monkeypatch.setenv("HEADLINE_FILTER_THRESHOLD", "0.9")
    args = import_articles.parse_args([])
    assert args.headline_filter is False and args.headline_threshold == 0.9
    monkeypatch.setenv("HEADLINE_FILTER_THRESHOLD", "not a number")
    assert import_articles.parse_args([]).headline_threshold == 0.5


def test_a_malformed_prediction_means_no_filtering():
    service, calls = make_service()
    service.headline_filter = lambda texts: ["not_transfer"] * len(texts)  # strings instead of dicts
    report = service.import_articles(ImportRequest(feed_urls=["https://ok"]))
    assert len(calls) == 3 and report.articles_new == 3
    assert "failed" in import_articles.filter_summary(service.filter_stats)
