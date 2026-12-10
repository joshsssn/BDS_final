"""Tests of the BDS test set and its evaluation script (eval/), without network, database or LLM."""

import json
from pathlib import Path

import pytest

from app.llm.client import FakeChatModel
from eval.run_eval import (
    Question,
    citation_found,
    citation_ids,
    classifier_check,
    collect,
    fake_ask,
    load_questions,
    main,
    matches,
    numbers_in,
    percentile,
    retrieval_check,
    run_judge,
    score,
    summarise,
)

QUESTIONS = load_questions()


def make_question(**overrides) -> Question:
    """A small answerable question, overridable field by field."""
    fields = {"id": "X1", "question": "Q?", "category": "graph", "expected_answer": "Neymar for €222M",
              "must_include": ["Neymar", "num:222000000"],
              "expected_citations": ["Player:68290|Transfer:b02956fced0b6759"],
              "answerable": True, "notes": ""}
    return Question(**{**fields, **overrides})


# --- the test set itself ------------------------------------------------------------------------------------------


def test_twenty_questions_with_five_without_answer():
    assert len(QUESTIONS) == 20
    assert len({item.id for item in QUESTIONS}) == 20
    assert sum(not item.answerable for item in QUESTIONS) == 5
    assert {item.category for item in QUESTIONS} == {"graph", "documents", "both", "no_answer"}
    assert sum(item.category in ("graph", "both") for item in QUESTIONS) >= 7
    assert sum(item.category in ("documents", "both") for item in QUESTIONS) >= 7


def test_proposal_examples_are_included():
    examples = {item.question for item in QUESTIONS if item.proposal_example}
    assert examples == {
        "Which left-backs under 23 are valued below €10M in the Premier League?",
        "Can a player be registered with three clubs in one season?",
        "What fee did Real Madrid pay Tottenham in 2013?",
    }


def test_every_item_is_documented_and_consistent():
    for item in QUESTIONS:
        assert item.notes and item.expected_answer
        if item.answerable:
            assert item.must_include and item.expected_citations, item.id
            # The reference answer must pass its own deterministic check.
            assert all(matches(fact, item.expected_answer) for fact in item.must_include), item.id
        else:
            assert item.expected_citations == [], item.id
        for cid in item.expected_citations:
            assert all(":" in option for option in cid.split("|")), cid


def test_document_items_name_an_existing_document_and_passage():
    docs = Path(__file__).resolve().parents[1] / "data" / "docs"
    if not docs.exists():
        pytest.skip("document corpus not downloaded")
    for item in QUESTIONS:
        for cid in item.expected_citations:
            if cid.startswith("Doc:"):
                path = docs / f"{cid[4:].split('#')[0]}.txt"
                assert path.exists(), cid
                if item.expected_passage:
                    assert item.expected_passage in path.read_text(encoding="utf-8"), item.id


# --- matching -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("text, value", [
    ("€222M", 222e6), ("222 million", 222e6), ("2,773,000,000", 2.773e9), ("€2.77bn", 2.77e9),
    ("16 weeks", 16), ("eight weeks", 8), ("10%", 10),
])
def test_numbers_in_text(text, value):
    assert value in numbers_in(text)


def test_matches_alternatives_accents_and_tolerance():
    assert matches("Joao Neves", "João Neves (PSG)")
    assert matches("Hakimi|Donnarumma", "via Gianluigi Donnarumma")
    assert matches("num:2773000000", "Chelsea spent about €2.77bn")
    assert not matches("num:2773000000", "Chelsea spent about €2.5bn")
    assert matches("num:8", "between eight and 12 weeks")
    assert not matches("num:8", "between 9 and 12 weeks")
    assert matches("10%|10 per cent", "capped at 10 per cent")
    assert not matches("Inter", "Genoa first")
    assert not matches("Inter", "the international transfer network")  # whole words only
    assert matches("Inter", "Genoa, Hellas Verona and Inter.")
    assert not matches("5%|5 %", "a 15% levy")


def test_citations_are_matched_by_prefix_and_alternatives():
    response = {"citations": [{"id": "Doc:fifa_rstp_2025#article-5", "label": "RSTP"}, "Club:294"],
                "claims": [{"text": "x", "evidence_ids": ["Valuation:581678-2023-12-22"]}]}
    cited = citation_ids(response)
    assert citation_found("Doc:fifa_rstp_2025", cited)
    assert citation_found("Valuation:581678-", cited)
    assert citation_found("Player:1|Club:294", cited)
    assert not citation_found("Doc:uefa_clfs_2026", cited)
    # A prefix only counts up to a boundary: another id that merely starts with the same digits is not a match.
    assert not citation_found("Player:28003", ["Player:280031"])
    assert not citation_found("Doc:fifa_rstp_2025", ["Doc:fifa_rstp_2025_annex#a"])
    assert citation_found("Player:28003", ["Player:28003"])


# --- scoring ------------------------------------------------------------------------------------------------------


def test_score_answerable():
    item = make_question()
    good = {"answer": "Neymar moved for 222 million euros.", "citations": [{"id": "Transfer:b02956fced0b6759"}],
            "refused": False, "route": "graph", "latency_s": 3.2}
    result = score(item, good)
    assert (result.answer_correct, result.citations_correct, result.refusal_correct) == (True, True, True)
    assert result.latency_s == 3.2
    wrong = score(item, {**good, "answer": "Neymar moved for 200 million.", "citations": []})
    assert not wrong.answer_correct and wrong.missing_facts == ["num:222000000"]
    assert not wrong.citations_correct and wrong.missing_citations == ["Player:68290|Transfer:b02956fced0b6759"]
    refused = score(item, {**good, "refused": True})
    assert not refused.answer_correct and not refused.refusal_correct


def test_score_unanswerable_and_errors():
    item = make_question(category="no_answer", answerable=False, must_include=["2015"], expected_citations=[])
    assert score(item, {"answer": "Our data starts in 2015.", "refused": True}).answer_correct
    guess = score(item, {"answer": "€100M in 2013.", "refused": False})
    assert not guess.answer_correct and not guess.refusal_correct and guess.citations_correct is None
    hedged = make_question(category="no_answer", answerable=False, must_include=["2015"], expected_citations=[],
                           must_not_include=["num:100000000|num:101000000"])
    sneaky = score(hedged, {"answer": "Our data starts in 2015, but it was about €101M.", "refused": True})
    assert not sneaky.answer_correct and sneaky.refusal_correct and sneaky.forbidden_facts
    failed = score(item, None, error="TimeoutError", latency=12.0)
    assert failed.error == "TimeoutError" and not failed.refusal_correct and failed.latency_s == 12.0


def test_percentile_and_summary():
    assert percentile([], 50) is None
    assert percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.5
    assert percentile([1.0, 2.0, 3.0, 4.0], 95) == pytest.approx(3.85)
    scores = [score(item, fake_ask(item.question)) for item in QUESTIONS]
    metrics = summarise(scores)
    assert metrics["overall"]["refusal"] == {"correct": 20, "total": 20, "rate": 1.0}
    assert metrics["overall"]["answer"]["correct"] == 19  # the fake fails G03 on purpose
    assert metrics["overall"]["citations"] == {"correct": 14, "total": 15, "rate": 0.933}  # and D02's citation
    assert metrics["by_category"]["no_answer"]["citations"]["total"] == 0


# --- asking, cache, judge and report -------------------------------------------------------------------------------


def test_collect_caches_and_only_missing_reasks_failures(tmp_path):
    cache = tmp_path / "answers.jsonl"
    items = QUESTIONS[:3]
    calls = []

    def flaky(question):
        calls.append(question)
        if question == items[1].question and len(calls) == 2:
            raise RuntimeError("boom")
        return {"answer": "ok", "refused": False, "citations": []}

    first = collect(items, flaky, cache, only_missing=False, log=lambda _: None)
    assert first[items[1].id]["error"] == "RuntimeError: boom" and len(calls) == 3
    second = collect(items, flaky, cache, only_missing=True, log=lambda _: None)
    assert len(calls) == 4 and second[items[1].id]["error"] is None  # only the failed one was asked again
    assert len(cache.read_text(encoding="utf-8").splitlines()) == 3


def test_judge_is_cached_and_separate(tmp_path):
    items = QUESTIONS[:2]
    cache = {item.id: {"response": {"answer": item.expected_answer, "refused": False}} for item in items}
    scores = [score(item, cache[item.id]["response"]) for item in items]
    model = FakeChatModel(script=[{"correct": True, "reason": "matches"}, {"correct": False, "reason": "wrong"}])
    path = tmp_path / "judgements.jsonl"
    run_judge(items, cache, scores, path, model=model)
    assert [row.judge_correct for row in scores] == [True, False]
    run_judge(items, cache, scores, path, model=FakeChatModel())  # same answers: no new LLM call
    assert [row.judge_correct for row in scores] == [True, False]
    assert all(row.answer_correct for row in scores)  # the deterministic score is untouched


def test_retrieval_and_classifier_checks_with_stubs():
    def search(query, k=5):  # pylint: disable=unused-argument
        text = "Players may be registered with a maximum of three clubs during one"
        return [{"doc_id": "fifa_rstp_2025", "text": text}]

    rows = {row["id"]: row for row in retrieval_check(QUESTIONS, search=search)}
    assert rows["D01"]["doc_hit"] and rows["D01"]["passage_hit"] and rows["D01"]["doc_rank"] == 1
    assert not rows["D04"]["doc_hit"] and "G01" not in rows
    result = classifier_check(lambda texts: [{"label": "rumour", "scores": {"rumour": 0.9}} for _ in texts])
    assert result["correct"] and result["predicted"] == "rumour"


def test_dry_run_end_to_end(tmp_path):
    metrics = main(["--dry-run", "--out", str(tmp_path)])
    assert metrics["overall"]["questions"] == 20
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "DRY RUN" in report and "### G03" in report and "### D02" in report
    payload = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert len(payload["questions"]) == 20 and payload["dry_run"] is True
    rescored = main(["--score-only", "--out", str(tmp_path)], ask=lambda q: pytest.fail("must not ask"))
    assert rescored["overall"]["answer"] == metrics["overall"]["answer"]
