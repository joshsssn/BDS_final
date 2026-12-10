"""Evaluation of the assistant (GraphRAG + document RAG) on the 20-question test set of the proposal.

Run from the repository root:

    python -m eval.run_eval                  # ask every question, score, write the report
    python -m eval.run_eval --only-missing   # reuse cached answers, ask only the missing or failed ones
    python -m eval.run_eval --score-only     # no question asked: score the cached answers again
    python -m eval.run_eval --judge          # also ask an LLM judge (recorded separately, cached)
    python -m eval.run_eval --retrieval      # also measure the document retriever alone (hit@k)
    python -m eval.run_eval --dry-run        # fake assistant, no network: checks the pipeline end to end

Each question of `eval/questions.jsonl` is sent to `app.agent.service.ask` (imported lazily, so this module and
its tests never need Neo4j, the index or an LLM). Answers are cached in `results/rag_eval/answers.jsonl`;
`results/rag_eval/report.md` and `results/rag_eval/metrics.json` hold the scores, one row per question.

Three scores, as promised in the proposal, plus latency:

- correct answer: deterministic, every `must_include` item is found in the answer (case- and accent-insensitive;
  `a|b` means either; `num:X` matches any number of the answer equal to X, 1 % tolerance from 10,000 on). For a
  question without an answer in our data, the answer is correct when the assistant refuses (and still mentions
  its `must_include` items, e.g. "2015" for the data start). The optional LLM judge is reported in its own column;
- correct citations: every `expected_citations` item is matched, by prefix, by one returned citation id (the
  `citations[*].id` of the response plus the `evidence_ids` of its kept claims); `a|b` means either. Not scored
  for unanswerable questions;
- correct refusal: `refused == (not answerable)`, on all 20 questions;
- latency: p50 and p95 of `latency_s` (the response's own value, else the wall time measured here).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import time
import unicodedata
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "eval" / "questions.jsonl"
RESULTS = ROOT / "results" / "rag_eval"
DRY_RUN_RESULTS = ROOT / "results" / "rag_eval_dryrun"
CATEGORIES = ("graph", "documents", "both", "no_answer")
# Proposal example 3 is a headline for the classifier, not a question: checked apart with `--classifier`.
PROPOSAL_HEADLINE = ("Chelsea in talks to sign Benfica midfielder", "rumour")
# Relative tolerance on large numbers (fees, values): "€2.77bn" stands for 2,773,000,000.
NUMBER_TOLERANCE = 0.01
EXACT_BELOW = 10_000
WORD_NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "twenty-one": 21, "twenty-five": 25,
}

Row = dict[str, Any]
AskFn = Callable[[str], Row]


# ---------------------------------------------------------------------------------------------------------------
# Test set
# ---------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Question:  # pylint: disable=too-many-instance-attributes
    """One test question with what a correct answer must contain (see `eval/README.md`)."""

    id: str
    question: str
    category: str
    expected_answer: str
    must_include: list[str]
    expected_citations: list[str]
    answerable: bool
    notes: str
    expected_passage: str | None = None
    proposal_example: bool = False
    # Facts a correct answer must NOT state (e.g. a guessed fee for a question without answer); same syntax.
    must_not_include: list[str] = field(default_factory=list)


def load_questions(path: Path = QUESTIONS) -> list[Question]:
    """Read and validate the test set (one JSON object per line)."""
    questions = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        item = Question(**json.loads(line))
        if item.category not in CATEGORIES:
            raise ValueError(f"line {number}: unknown category {item.category!r}")
        if item.answerable == (item.category == "no_answer"):
            raise ValueError(f"line {number}: `answerable` must be false exactly for the no_answer category")
        questions.append(item)
    if len({item.id for item in questions}) != len(questions):
        raise ValueError("duplicate question ids")
    return questions


# ---------------------------------------------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------------------------------------------

_NUMBER = re.compile(
    r"(?<![\w.])(\d{1,3}(?:[ ,  ]\d{3})+|\d+(?:[.,]\d+)?)\s*"
    + r"(%|bn|billion|m\b|M€|million|millions|k\b)?",
    re.IGNORECASE,
)
_SCALES = {"bn": 1e9, "billion": 1e9, "m": 1e6, "m€": 1e6, "million": 1e6, "millions": 1e6, "k": 1e3}


def normalise(text: str) -> str:
    """Lower case, accents removed, typographic quotes and dashes flattened, spaces collapsed."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = text.replace("’", "'").replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", text).strip().lower()


def numbers_in(text: str) -> list[float]:
    """Every number of `text` with its scale applied (`€222M` -> 2.22e8, `16 weeks` -> 16, `eight` -> 8)."""
    values = []
    for raw, unit in _NUMBER.findall(text):
        compact = re.sub(r"[ ,  ](?=\d{3}\b)", "", raw).replace(",", ".")
        try:
            value = float(compact)
        except ValueError:
            continue
        values.append(value * _SCALES.get((unit or "").lower(), 1.0))
    words = re.findall(r"[a-z]+(?:-[a-z]+)?", normalise(text))
    values += [float(WORD_NUMBERS[word]) for word in words if word in WORD_NUMBERS]
    return values


def same_number(expected: float, found: float) -> bool:
    """Exact for small numbers (counts, years, percentages), 1 % tolerance for amounts."""
    if abs(expected) < EXACT_BELOW:
        return math.isclose(expected, found)
    return abs(found - expected) <= NUMBER_TOLERANCE * abs(expected)


def matches(item: str, answer: str) -> bool:
    """True when one alternative of `item` (`a|b|num:X`) is found in `answer`."""
    for option in (part.strip() for part in item.split("|")):
        if option.startswith("num:"):
            expected = numbers_in(option[4:])
            if expected and any(same_number(expected[0], value) for value in numbers_in(answer)):
                return True
        elif option and _text_pattern(option).search(normalise(answer)):
            return True
    return False


def _text_pattern(option: str) -> re.Pattern[str]:
    """`option` as a whole-word pattern: `Inter` does not match `international`, `5%` does not match `15%`."""
    text = normalise(option)
    start = r"(?<!\w)" if text[:1].isalnum() else ""
    end = r"(?!\w)" if text[-1:].isalnum() else ""
    return re.compile(start + re.escape(text) + end)


def citation_ids(response: Row) -> list[str]:
    """Ids cited by a response: `citations[*].id` plus the `evidence_ids` of its claims."""
    ids = [str(item.get("id", "")) if isinstance(item, dict) else str(item) for item in response.get("citations") or []]
    for claim in response.get("claims") or []:
        if isinstance(claim, dict):
            ids += [str(value) for value in claim.get("evidence_ids") or []]
    return [value for value in ids if value]


def citation_found(expected: str, cited: Iterable[str]) -> bool:
    """True when one alternative of `expected` is a cited id or a prefix of one ending at a boundary.

    `Doc:x` matches `Doc:x#article-5` and `Valuation:1-` matches `Valuation:1-2023-12-22`, but `Player:28003`
    does not match `Player:280031` and `Doc:x` does not match `Doc:x_annex`.
    """
    cited = list(cited)
    for option in (part.strip() for part in expected.split("|")):
        for cid in cited:
            if option and cid.startswith(option) and (
                len(cid) == len(option) or not option[-1].isalnum() or cid[len(option)] == "#"
            ):
                return True
    return False


# ---------------------------------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------------------------------


@dataclass
class Score:  # pylint: disable=too-many-instance-attributes
    """Scores of one question (None = not applicable)."""

    id: str
    category: str
    answerable: bool
    refused: bool
    answer_correct: bool
    citations_correct: bool | None
    refusal_correct: bool
    latency_s: float | None
    missing_facts: list[str] = field(default_factory=list)
    missing_citations: list[str] = field(default_factory=list)
    forbidden_facts: list[str] = field(default_factory=list)
    route: str | None = None
    error: str | None = None
    judge_correct: bool | None = None
    judge_reason: str | None = None


def score(question: Question, response: Row | None, error: str | None = None, latency: float | None = None) -> Score:
    """Score one response against its question; a missing response (error) fails every check."""
    if response is None:
        return Score(question.id, question.category, question.answerable, False, False,
                     False if question.answerable else None, False, latency,
                     missing_facts=list(question.must_include), missing_citations=list(question.expected_citations),
                     error=error or "no response")
    answer = str(response.get("answer") or "")
    refused = bool(response.get("refused"))
    missing = [item for item in question.must_include if not matches(item, answer)]
    forbidden = [item for item in question.must_not_include if matches(item, answer)]
    if question.answerable:
        answer_correct = not refused and not missing and not forbidden
        cited = citation_ids(response)
        missing_citations = [item for item in question.expected_citations if not citation_found(item, cited)]
        citations_correct: bool | None = not missing_citations
    else:
        answer_correct = refused and not missing and not forbidden  # a refusal that still guesses is wrong
        missing_citations, citations_correct = [], None
    reported = response.get("latency_s")
    return Score(
        id=question.id, category=question.category, answerable=question.answerable, refused=refused,
        answer_correct=answer_correct, citations_correct=citations_correct,
        refusal_correct=refused == (not question.answerable),
        latency_s=float(reported) if isinstance(reported, (int, float)) else latency,
        missing_facts=missing, missing_citations=missing_citations, forbidden_facts=forbidden,
        route=response.get("route"), error=error,
    )


def percentile(values: list[float], q: float) -> float | None:
    """Linear-interpolated percentile (q in [0, 100]) of `values`, None when empty."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def rate(flags: Iterable[bool | None]) -> dict[str, Any]:
    """Share of True among the applicable (non-None) flags."""
    kept = [flag for flag in flags if flag is not None]
    return {"correct": sum(kept), "total": len(kept), "rate": round(sum(kept) / len(kept), 3) if kept else None}


def summarise(scores: list[Score]) -> dict[str, Any]:
    """Overall and per-category metrics."""

    def block(rows: list[Score]) -> dict[str, Any]:
        latencies = [row.latency_s for row in rows if row.latency_s is not None]
        return {
            "questions": len(rows),
            "answer": rate(row.answer_correct for row in rows),
            "citations": rate(row.citations_correct for row in rows),
            "refusal": rate(row.refusal_correct for row in rows),
            "judge": rate(row.judge_correct for row in rows),
            "errors": sum(row.error is not None for row in rows),
            "latency_p50_s": _round(percentile(latencies, 50)),
            "latency_p95_s": _round(percentile(latencies, 95)),
            "latency_mean_s": _round(statistics.fmean(latencies) if latencies else None),
        }

    by_category = {cat: block([row for row in scores if row.category == cat]) for cat in CATEGORIES}
    return {"overall": block(scores), "by_category": {k: v for k, v in by_category.items() if v["questions"]}}


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 2)


# ---------------------------------------------------------------------------------------------------------------
# Asking (with cache)
# ---------------------------------------------------------------------------------------------------------------


def default_ask() -> AskFn:
    """`app.agent.service.ask`, imported only when questions are really asked."""
    from app.agent.service import ask  # pylint: disable=import-outside-toplevel,import-error,no-name-in-module

    return ask


def fake_ask(question: str) -> Row:
    """Deterministic stand-in for the assistant (dry run): perfect on the test set except G03 and D02.

    It answers from the expected answers and citations, refuses the unanswerable questions, and fails two
    questions on purpose (wrong path, missing citation) so that the report shows how failures look.
    """
    by_text = {item.question: item for item in load_questions()}
    item = by_text.get(question)
    if item is None or not item.answerable:
        reason = "The data starts in 2015 and does not cover this." if item and item.id == "N01" else "Not in my data."
        return {"answer": reason, "claims": [], "citations": [], "refused": True, "route": "none",
                "tool_calls": [], "latency_s": 0.4}
    answer = item.expected_answer
    citations = [{"id": cid.split("|")[0], "label": cid} for cid in item.expected_citations]
    if item.id == "G03":
        answer = "Messi and Haaland are connected through Kylian Mbappé."
    if item.id == "D02":
        citations = []
    route = {"graph": "graph", "documents": "documents", "both": "both"}[item.category]
    return {"answer": answer, "claims": [], "citations": citations, "refused": False, "route": route,
            "tool_calls": [{"tool": "fake"}], "latency_s": 1.0 + len(answer) / 200}


def read_cache(path: Path) -> dict[str, Row]:
    """Cached rows by question id (the last row wins)."""
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {row["id"]: row for row in rows}


def write_cache(path: Path, rows: dict[str, Row], order: list[str]) -> None:
    """Rewrite the cache in test-set order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for qid in order:
            if qid in rows:
                out.write(json.dumps(rows[qid], ensure_ascii=False, default=str) + "\n")


def collect(questions: list[Question], ask: AskFn, cache_path: Path, only_missing: bool,
            log: Callable[[str], None] = print) -> dict[str, Row]:
    """Ask the questions (all, or only those without a cached successful answer) and update the cache.

    Cached answers of other questions are kept, so a partial run (`--ids`) never loses earlier work.
    """
    cache = read_cache(cache_path)
    order = [item.id for item in questions] + [qid for qid in cache if qid not in {q.id for q in questions}]
    for item in questions:
        cached = cache.get(item.id)
        if only_missing and cached and cached.get("error") is None and cached.get("question") == item.question:
            continue
        start = time.perf_counter()
        try:
            response, error = dict(ask(item.question)), None
        except Exception as exc:  # pylint: disable=broad-except  # one failure must not stop the run
            response, error = None, f"{type(exc).__name__}: {exc}"
        wall = round(time.perf_counter() - start, 3)
        cache[item.id] = {"id": item.id, "question": item.question, "response": response, "error": error,
                          "wall_s": wall, "asked_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        log(f"{item.id} {'ERROR ' + error if error else 'ok'} ({wall:.1f} s)")
        write_cache(cache_path, cache, order)  # after each question: an interrupted run loses nothing
    return cache


# ---------------------------------------------------------------------------------------------------------------
# Optional checks: LLM judge, retriever alone, classifier on the proposal headline
# ---------------------------------------------------------------------------------------------------------------

JUDGE_PROMPT = """You grade the answer of a football scouting assistant against a reference answer.
Question: {question}
Reference answer (verified on the data): {expected}
The question {answerable}.
Assistant answer: {answer}
Assistant refused: {refused}
Is the assistant answer correct? It is correct when it states the key facts of the reference (rounding and
formatting differences are fine, extra correct detail is fine) and contains no contradicting fact; for a question
with no answer in the data it is correct only if the assistant declines rather than guessing."""


def judge_one(model: Any, question: Question, response: Row | None) -> tuple[bool, str]:
    """Ask the LLM judge for one verdict (structured output: correct + reason)."""
    from pydantic import BaseModel  # pylint: disable=import-outside-toplevel

    from app.llm.client import structured  # pylint: disable=import-outside-toplevel

    class Verdict(BaseModel):
        """Verdict of the judge."""

        correct: bool
        reason: str

    response = response or {}
    prompt = JUDGE_PROMPT.format(
        question=question.question, expected=question.expected_answer,
        answerable="has an answer in our data" if question.answerable else "has NO answer in our data",
        answer=response.get("answer") or "(no answer)", refused=bool(response.get("refused")),
    )
    verdict = structured(model, Verdict).invoke(prompt)
    return bool(verdict.correct), str(verdict.reason)[:300]


def run_judge(questions: list[Question], cache: dict[str, Row], scores: list[Score], path: Path,
              model: Any = None) -> None:
    """Fill `judge_correct` on `scores`; verdicts are cached in `path` (one LLM call per new answer only)."""
    if model is None:
        from app.llm.client import get_chat_model  # pylint: disable=import-outside-toplevel

        model = get_chat_model("large")
    verdicts = read_cache(path)
    by_id = {row.id: row for row in scores}
    for item in questions:
        response = (cache.get(item.id) or {}).get("response")
        key = json.dumps(response, sort_keys=True, ensure_ascii=False, default=str)
        cached = verdicts.get(item.id)
        if not cached or cached.get("response_key") != key:
            try:
                correct, reason = judge_one(model, item, response)
            except Exception as exc:  # pylint: disable=broad-except
                correct, reason = None, f"judge error: {type(exc).__name__}: {exc}"
            verdicts[item.id] = {"id": item.id, "correct": correct, "reason": reason, "response_key": key}
        by_id[item.id].judge_correct = verdicts[item.id]["correct"]
        by_id[item.id].judge_reason = verdicts[item.id]["reason"]
    write_cache(path, verdicts, [item.id for item in questions])


def retrieval_check(questions: list[Question], k: int = 5, search: Callable[..., list[Row]] | None = None) -> list[Row]:
    """Document retriever alone: is the expected document (and passage) in the top-k chunks of the question?"""
    if search is None:
        from rag.retrieve import search  # pylint: disable=import-outside-toplevel
    rows = []
    for item in questions:
        docs = [cid.split(":", 1)[1].split("#")[0] for cid in item.expected_citations if cid.startswith("Doc:")]
        if not docs:
            continue
        hits = search(item.question, k=k)
        found_docs = [hit.get("doc_id") for hit in hits]
        passage = normalise(item.expected_passage or "")[:60]
        rows.append({
            "id": item.id, "expected_doc": docs[0], "doc_hit": docs[0] in found_docs,
            "doc_rank": found_docs.index(docs[0]) + 1 if docs[0] in found_docs else None,
            "passage_hit": bool(passage) and any(passage in normalise(hit.get("text", "")) for hit in hits),
            "top_docs": found_docs,
        })
    return rows


def classifier_check(classify: Callable[[list[str]], list[Row]] | None = None) -> Row:
    """Proposal example 3: the fine-tuned classifier on 'Chelsea in talks to sign Benfica midfielder'."""
    if classify is None:
        from classifier.predict import classify  # pylint: disable=import-outside-toplevel
    headline, expected = PROPOSAL_HEADLINE
    result = classify([headline])[0]
    return {"headline": headline, "expected": expected, "predicted": result["label"],
            "correct": result["label"] == expected, "scores": result.get("scores", {})}


# ---------------------------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------------------------


def _fmt_rate(block: dict[str, Any]) -> str:
    if not block["total"]:
        return "n/a"
    return f"{block['correct']}/{block['total']} ({100 * block['rate']:.0f} %)"


def _mark(flag: bool | None) -> str:
    return "n/a" if flag is None else ("yes" if flag else "**no**")


def render(  # pylint: disable=too-many-locals
    questions: list[Question], scores: list[Score], metrics: dict[str, Any], extras: Row
) -> str:
    """Markdown report: summary tables, one row per question, then the failures in detail."""
    overall = metrics["overall"]
    judged = overall["judge"]["total"] > 0
    lines = [
        "# Assistant evaluation on the 20-question test set",
        "",
        f"Generated {extras['generated_at']} by `python -m eval.run_eval`"
        + (" (DRY RUN, fake assistant)." if extras.get("dry_run") else "."),
        "Protocol: `eval/README.md`. Questions and expected answers: `eval/questions.jsonl`.",
        "",
        "## Summary",
        "",
        "| Scope | Questions | Correct answers | Correct citations | Correct refusals |"
        + (" LLM judge |" if judged else "") + " Latency p50 / p95 (s) |",
        "|---|---|---|---|---|" + ("---|" if judged else "") + "---|",
    ]
    blocks = [("all", overall)] + list(metrics["by_category"].items())
    for name, block in blocks:
        lines.append(
            f"| {name} | {block['questions']} | {_fmt_rate(block['answer'])} | {_fmt_rate(block['citations'])} | "
            f"{_fmt_rate(block['refusal'])} |" + (f" {_fmt_rate(block['judge'])} |" if judged else "")
            + f" {block['latency_p50_s']} / {block['latency_p95_s']} |"
        )
    lines += ["", f"Errors (no response): {overall['errors']}.", "", "## Per question", "",
              "| Id | Category | Route | Refused | Answer | Citations | Refusal |" + (" Judge |" if judged else "")
              + " Latency (s) | Missing |",
              "|---|---|---|---|---|---|---|" + ("---|" if judged else "") + "---|---|"]
    for row in scores:
        missing = "; ".join(
            [*(f"fact `{m}`" for m in row.missing_facts), *(f"cite `{m}`" for m in row.missing_citations),
             *(f"forbidden `{m}`" for m in row.forbidden_facts)]
        )
        if row.error:
            missing = f"error: {row.error}"
        latency = "" if row.latency_s is None else f"{row.latency_s:.1f}"
        lines.append(
            f"| {row.id} | {row.category} | {row.route or ''} | {'yes' if row.refused else 'no'} | "
            f"{_mark(row.answer_correct)} | "
            f"{_mark(row.citations_correct)} | {_mark(row.refusal_correct)} |"
            + (f" {_mark(row.judge_correct)} |" if judged else "") + f" {latency} | {missing.replace('|', '/')} |"
        )
    by_id = {item.id: item for item in questions}
    failures = [
        row for row in scores
        if not (row.answer_correct and row.refusal_correct and row.citations_correct is not False)
    ]
    lines += ["", "## Failures in detail", ""]
    if not failures:
        lines.append("None.")
    for row in failures:
        item = by_id[row.id]
        lines += [f"### {row.id} ({row.category}): {item.question}", "", f"- Expected: {item.expected_answer}",
                  f"- Got: {extras['answers'].get(row.id, '(no answer)')[:600]}".replace("\n", " ")]
        if row.missing_facts:
            lines.append(f"- Missing facts: {', '.join(row.missing_facts)}")
        if row.forbidden_facts:
            lines.append(f"- Forbidden facts stated: {', '.join(row.forbidden_facts)}")
        if row.missing_citations:
            lines.append(f"- Missing citations: {', '.join(row.missing_citations)}")
        if row.judge_reason:
            lines.append(f"- Judge: {row.judge_reason}")
        lines.append("")
    if extras.get("retrieval"):
        hits = extras["retrieval"]
        lines += ["## Document retriever alone (top-k)", "",
                  f"Expected document in top {extras['k']}: {sum(r['doc_hit'] for r in hits)}/{len(hits)}; "
                  f"expected passage in top {extras['k']}: {sum(r['passage_hit'] for r in hits)}/{len(hits)}.", "",
                  "| Id | Expected doc | Rank | Passage found |", "|---|---|---|---|"]
        lines += [
            f"| {r['id']} | {r['expected_doc']} | {r['doc_rank'] or '-'} | {_mark(r['passage_hit'])} |" for r in hits
        ]
        lines.append("")
    if extras.get("classifier"):
        result = extras["classifier"]
        lines += ["## Proposal example 3 (headline classifier)", "",
                  f"\"{result['headline']}\": expected `{result['expected']}`, predicted `{result['predicted']}` "
                  f"({'correct' if result['correct'] else 'wrong'}).", ""]
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description="Evaluate the assistant on eval/questions.jsonl.")
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--out", type=Path, default=None, help="output folder (default results/rag_eval)")
    parser.add_argument("--only-missing", action="store_true", help="ask only questions without a cached answer")
    parser.add_argument("--score-only", action="store_true", help="score the cached answers, ask nothing")
    parser.add_argument("--ids", nargs="*", help="restrict to these question ids")
    parser.add_argument("--judge", action="store_true", help="add an LLM-judge verdict (cached, separate column)")
    parser.add_argument("--retrieval", action="store_true", help="also evaluate rag.retrieve.search alone")
    parser.add_argument("--k", type=int, default=5, help="top-k of the retrieval check")
    parser.add_argument("--classifier", action="store_true", help="also check the proposal headline example")
    parser.add_argument("--dry-run", action="store_true", help="fake assistant, no network (results/rag_eval_dryrun)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, ask: AskFn | None = None) -> dict[str, Any]:
    """Run the evaluation and write answers.jsonl, metrics.json and report.md; return the metrics."""
    args = parse_args(argv)
    out = args.out or (DRY_RUN_RESULTS if args.dry_run else RESULTS)
    questions = load_questions(args.questions)
    if args.ids:
        questions = [item for item in questions if item.id in set(args.ids)]
    cache_path = out / "answers.jsonl"
    if args.score_only:
        cache = read_cache(cache_path)
    else:
        cache = collect(questions, ask or (fake_ask if args.dry_run else default_ask()), cache_path,
                        only_missing=args.only_missing)
    scores = [
        score(item, (cache.get(item.id) or {}).get("response"),
              (cache.get(item.id) or {}).get("error") if item.id in cache else "not asked yet",
              (cache.get(item.id) or {}).get("wall_s"))
        for item in questions
    ]
    if args.judge:
        run_judge(questions, cache, scores, out / "judgements.jsonl")
    metrics = summarise(scores)
    extras: Row = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "dry_run": args.dry_run,
        "k": args.k, "answers": {qid: str((row.get("response") or {}).get("answer", "")) for qid, row in cache.items()},
    }
    if args.retrieval:
        extras["retrieval"] = retrieval_check(questions, args.k)
        metrics["retrieval"] = extras["retrieval"]
    if args.classifier:
        extras["classifier"] = classifier_check()
        metrics["classifier"] = extras["classifier"]
    out.mkdir(parents=True, exist_ok=True)
    payload = {**metrics, "generated_at": extras["generated_at"], "dry_run": args.dry_run,
               "questions": [asdict(row) for row in scores]}
    (out / "metrics.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "report.md").write_text(render(questions, scores, metrics, extras), encoding="utf-8")
    overall = metrics["overall"]
    print(f"answers {_fmt_rate(overall['answer'])}, citations {_fmt_rate(overall['citations'])}, "
          f"refusals {_fmt_rate(overall['refusal'])}, p50 {overall['latency_p50_s']} s -> {out / 'report.md'}")
    return metrics


if __name__ == "__main__":
    main()
