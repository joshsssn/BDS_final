"""Gradio demo of the Football Scout Assistant, served by the Hugging Face Space on port 7860.

Two boxes, as promised in the proposal:

- "Ask the scout": a question goes to `app.agent.service.ask` (GraphRAG over the Neo4j transfer graph + document RAG
  over regulations and Wikipedia). The answer is shown with its citations (graph ids and document passages), the
  route taken, whether the assistant refused, the tool calls and the latency.
- "Classify a headline": a transfer headline goes to the fine-tuned classifier (`classifier.predict`) and comes back
  with one of four labels and the class probabilities.

The LLM behind the agent is a paid API with a small budget, so the app protects it: one question at a time per
worker (queue), a cooldown per browser session and a daily cap for the whole Space. Both back ends are imported
lazily and guarded, so the page always loads and says clearly what is unavailable.

Run locally with `python -m space.app` (Neo4j and the `.env` settings must be reachable).
"""

import csv
import html
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import gradio as gr

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "docs" / "manifest.csv"

AskFn = Callable[[str], dict[str, Any]]
ClassifyFn = Callable[[list[str]], list[dict[str, Any]]]

MIN_QUESTION_CHARS = 3
MAX_QUESTION_CHARS = 500  # same bound as the API (`AgentQuestion`)
MAX_HEADLINE_CHARS = 300
COOLDOWN_S = float(os.getenv("SPACE_COOLDOWN_S", "20"))
DAILY_QUESTION_CAP = int(os.getenv("SPACE_DAILY_QUESTION_CAP", "300"))
CONCURRENCY = int(os.getenv("SPACE_CONCURRENCY", "2"))

QUESTION_EXAMPLES = [
    "Which left-backs under 23 are valued below €10M in the Premier League?",
    "Can a player be registered with three clubs in one season?",
    "Where does Benfica usually sell its players?",
    "Who connects Kylian Mbappé to Erling Haaland through former teammates?",
    "What fee did Real Madrid pay Tottenham in 2013?",
]
HEADLINE_EXAMPLES = [
    "Chelsea in talks to sign Benfica midfielder",
    "Arsenal complete signing of Ajax defender on five-year deal",
    "Move collapses as Barcelona pull out of talks for Napoli striker",
    "Liverpool beat Everton 2-0 in the Merseyside derby",
]
LABEL_NAMES = {
    "rumour": "Rumour",
    "confirmed": "Confirmed",
    "denied_collapsed": "Denied / collapsed",
    "not_transfer": "Not a transfer",
}
ROUTE_NAMES = {
    "graph": "graph (Neo4j GraphRAG)",
    "documents": "documents (regulations and Wikipedia RAG)",
    "both": "graph + documents",
    "none": "none (no source used)",
}
TRANSFERMARKT_URLS = {
    "Player": "https://www.transfermarkt.com/-/profil/spieler/{id}",
    "Club": "https://www.transfermarkt.com/-/startseite/verein/{id}",
}


# --------------------------------------------------------------------------------------------- back ends (lazy)


def default_ask(question: str) -> dict[str, Any]:
    """Call the agent through its shared contract `app.agent.service.ask` (imported on first use)."""
    from app.agent.service import ask  # pylint: disable=import-outside-toplevel

    return ask(question)


_classifier_lock = threading.Lock()
_classifier_loaded = False  # pylint: disable=invalid-name


def default_classify(texts: list[str]) -> list[dict[str, Any]]:
    """Call the fine-tuned classifier through `classifier.predict` (the model is loaded once, on first use)."""
    global _classifier_loaded  # pylint: disable=global-statement
    from classifier import predict  # pylint: disable=import-outside-toplevel

    with _classifier_lock:
        if not _classifier_loaded:
            predict.load_classifier()
            _classifier_loaded = True
    return predict.classify(texts)


# --------------------------------------------------------------------------------------------- rate limiting


def utc_today() -> date:
    """Current UTC date (the daily cap resets at midnight UTC, whatever the host time zone)."""
    return datetime.now(timezone.utc).date()


@dataclass
class DailyBudget:
    """Process-wide cap on questions per UTC day: protects the small LLM budget of the public Space."""

    cap: int
    day: date = field(default_factory=utc_today)
    used: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def take(self, today: date | None = None) -> bool:
        """Consume one question if the cap allows it; the counter resets every day."""
        today = today or utc_today()
        with self.lock:
            if today != self.day:
                self.day, self.used = today, 0
            if self.used >= self.cap:
                return False
            self.used += 1
            return True


BUDGET = DailyBudget(DAILY_QUESTION_CAP)


def cooldown_left(last_ask: float | None, now: float, cooldown_s: float = COOLDOWN_S) -> float:
    """Seconds this session still has to wait before its next question (0 when it may ask)."""
    if last_ask is None:
        return 0.0
    return max(0.0, cooldown_s - (now - last_ask))


# --------------------------------------------------------------------------------------------- rendering


def citation_url(citation: dict[str, Any]) -> str | None:
    """Link of a citation: its own `url`, else the Transfermarkt page of a `Player:`/`Club:` graph id."""
    if citation.get("url"):
        return str(citation["url"])
    label, _, raw_id = str(citation.get("id", "")).partition(":")
    if label in TRANSFERMARKT_URLS and raw_id.isdigit():
        return TRANSFERMARKT_URLS[label].format(id=raw_id)
    return None


def render_citations(citations: list[dict[str, Any]]) -> str:
    """Markdown list of the citations: graph ids first, then document passages, each with its link if any."""
    if not citations:
        return "_No citations: nothing in the answer rests on the graph or the documents._"
    graph = [c for c in citations if not str(c.get("id", "")).startswith("Doc:")]
    documents = [c for c in citations if str(c.get("id", "")).startswith("Doc:")]
    lines: list[str] = []
    for title, group in (("Graph evidence", graph), ("Document passages", documents)):
        if not group:
            continue
        lines.append(f"**{title}**")
        for citation in group:
            cid = str(citation.get("id", "")).replace("`", "")  # shown in a code span: no escaping
            label = escape_md(str(citation.get("label") or ""))
            url = citation_url(citation)
            head = f"[`{cid}`]({url})" if url else f"`{cid}`"
            lines.append(f"- {head}" + (f" {label}" if label and label != cid else ""))
        lines.append("")
    return "\n".join(lines).strip()


def escape_md(text: str) -> str:
    """Neutralise HTML and the Markdown characters that could inject links or formatting into the page."""
    text = html.escape(text, quote=False)
    for char in ("[", "]", "(", ")", "`", "*", "_"):
        text = text.replace(char, "\\" + char)
    return text


def render_status(result: dict[str, Any]) -> str:
    """One status line: route, refusal, number of tool calls and latency."""
    route = ROUTE_NAMES.get(str(result.get("route", "none")), str(result.get("route", "none")))
    parts = [f"**Route:** {route}"]
    parts.append(
        "**Refused:** yes (the answer is not in our data, or the question is out of scope)"
        if result.get("refused")
        else "**Refused:** no"
    )
    parts.append(f"**Tool calls:** {len(result.get('tool_calls') or [])}")
    latency = result.get("latency_s")
    if isinstance(latency, (int, float)):
        parts.append(f"**Latency:** {latency:.1f} s")
    return " · ".join(parts)


def render_answer(result: dict[str, Any]) -> str:
    """Answer markdown, with a visible banner when the assistant refused."""
    answer = str(result.get("answer") or "").strip() or "_No answer._"
    if result.get("refused"):
        return f"> **The assistant declined to answer.**\n\n{answer}"
    return answer


# --------------------------------------------------------------------------------------------- handlers


def answer_question(  # pylint: disable=too-many-return-statements
    question: str,
    last_ask: float | None,
    ask_fn: AskFn | None = None,
    budget: DailyBudget | None = None,
    now: Callable[[], float] = time.monotonic,
) -> tuple[str, str, str, list[dict[str, Any]], float | None]:
    """Gradio handler of "Ask the scout".

    Returns (answer markdown, citations markdown, status markdown, tool calls, new last-ask timestamp). Validation,
    cooldown and daily-cap messages do not consume the cooldown; a back-end failure does (it still used a call).
    """
    question = (question or "").strip()
    if len(question) < MIN_QUESTION_CHARS:
        return "Please type a question.", "", "", [], last_ask
    if len(question) > MAX_QUESTION_CHARS:
        return f"Please keep the question under {MAX_QUESTION_CHARS} characters.", "", "", [], last_ask
    wait = cooldown_left(last_ask, now())
    if wait > 0:
        return (
            f"Please wait {wait:.0f} s before the next question (the demo runs on a small LLM budget).",
            "",
            "",
            [],
            last_ask,
        )
    if not (budget or BUDGET).take():
        return (
            "The daily question budget of this public demo is used up. Please come back tomorrow.",
            "",
            "",
            [],
            last_ask,
        )
    started = now()
    try:
        result = (ask_fn or default_ask)(question)
    except ImportError as error:  # details are only logged: the page shows the exception type at most
        print(f"[app] agent import failed: {error}", flush=True)
        return "The agent is not available in this build.", "", "", [], started
    except Exception as error:  # pylint: disable=broad-exception-caught  # shown to the user, never a stack trace
        return (
            f"The agent failed on this question ({type(error).__name__}). Please try again later.",
            "",
            "",
            [],
            started,
        )
    if not isinstance(result.get("latency_s"), (int, float)):
        result = {**result, "latency_s": now() - started}
    return (
        render_answer(result),
        render_citations(list(result.get("citations") or [])),
        render_status(result),
        list(result.get("tool_calls") or []),
        started,
    )


def classify_headline(headline: str, classify_fn: ClassifyFn | None = None) -> tuple[str, dict[str, float]]:
    """Gradio handler of "Classify a headline": (label markdown, {readable label: probability})."""
    headline = (headline or "").strip()
    if not headline:
        return "Please type a headline.", {}
    if len(headline) > MAX_HEADLINE_CHARS:
        return f"Please keep the headline under {MAX_HEADLINE_CHARS} characters.", {}
    try:
        prediction = (classify_fn or default_classify)([headline])[0]
    except ImportError as error:
        print(f"[app] classifier import failed: {error}", flush=True)
        return "The classifier is not available in this build.", {}
    except Exception as error:  # pylint: disable=broad-exception-caught
        return f"The classifier failed ({type(error).__name__}). Please try again later.", {}
    label = str(prediction.get("label", ""))
    scores = {LABEL_NAMES.get(name, name): float(prob) for name, prob in (prediction.get("scores") or {}).items()}
    return f"**{LABEL_NAMES.get(label, label)}**", scores


# --------------------------------------------------------------------------------------------- about


def documents_markdown(manifest: Path = MANIFEST) -> str:
    """Bulleted list of the RAG documents from `data/docs/manifest.csv` (title linked to its source)."""
    if not manifest.is_file():
        return "_The document manifest is not available in this build._"
    with manifest.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    lines = [f"{len(rows)} documents:"]
    for row in rows:
        title = escape_md(row.get("title", row.get("doc_id", "")))
        url = row.get("source_url", "")
        lines.append(f"- [{title}]({url})" if url.startswith("http") else f"- {title}")
    return "\n".join(lines)


ABOUT = """
### What this demo is

A scouting assistant for football transfers, built for the Business Data Science course (AIDAMS). It combines
**GraphRAG** over a Neo4j knowledge graph (a LangGraph agent plans up to 6 parameterised graph tool calls and a
deterministic verifier removes any claim whose graph ids or figures are not in the retrieved data), **document RAG**
over football regulations and Wikipedia pages, and a **fine-tuned headline classifier**.

### Data coverage

- **Graph:** [transfermarkt-datasets](https://github.com/dcaribou/transfermarkt-datasets) (CC0): players, clubs,
  transfers, market values and teammate links for 7 European leagues (Premier League, LaLiga, Serie A, Bundesliga,
  Ligue 1, Liga Portugal, Eredivisie) **since 2015**. Graph ids such as `Player:123` are Transfermarkt ids.
- **Headlines:** the classifier was trained on public transfer headlines (Guardian, BBC Sport, Sky Sports, GDELT),
  labelled into rumour / confirmed / denied or collapsed / not a transfer.

### Honest limits

- Nothing before 2015 and nothing outside the 7 leagues: the assistant says so rather than guessing.
- Market values and fees are Transfermarkt estimates, refreshed when the dataset was downloaded, not live.
- "Similar players" means shared teammate circles, not the same position or playing style.
- Predicted moves are machine-learning hypotheses and rumours are press reports: both are labelled as such.
- Answers are written by an LLM from retrieved data; the verifier removes unsupported claims but the wording can
  still be imperfect. Opinions on a player's level, betting and match results are out of scope.
- This public demo has a small LLM budget: one question every few seconds per visitor and a daily cap.
"""


# --------------------------------------------------------------------------------------------- layout


# pylint: disable-next=too-many-locals
def build_demo(ask_fn: AskFn | None = None, classify_fn: ClassifyFn | None = None) -> gr.Blocks:
    """Build the Blocks app; the back ends are injectable for tests."""
    with gr.Blocks(title="Football Scout Assistant") as demo:
        gr.Markdown(
            "# Football Scout Assistant\n"
            "Ask transfer questions answered from a Neo4j transfer graph and football regulations, with every "
            "claim cited, or tag a transfer headline."
        )
        last_ask = gr.State(None)
        with gr.Tab("Ask the scout"):
            question = gr.Textbox(label="Question", placeholder=QUESTION_EXAMPLES[0], lines=2, max_lines=4)
            ask_button = gr.Button("Ask", variant="primary")
            status = gr.Markdown()
            answer = gr.Markdown(label="Answer")
            with gr.Accordion("Citations", open=True):
                citations = gr.Markdown()
            with gr.Accordion("Tool calls", open=False):
                tool_calls = gr.JSON(label="Tool calls")
            gr.Examples(examples=[[example] for example in QUESTION_EXAMPLES], inputs=[question], label="Examples")

            def on_ask(text: str, last: float | None):
                return answer_question(text, last, ask_fn)

            outputs = [answer, citations, status, tool_calls, last_ask]
            # One concurrency group for the button and Enter, so that CONCURRENCY bounds the LLM calls in total.
            limits = {"concurrency_limit": CONCURRENCY, "concurrency_id": "ask"}
            ask_button.click(on_ask, [question, last_ask], outputs, api_name="ask", **limits)
            question.submit(on_ask, [question, last_ask], outputs, api_name=False, **limits)

        with gr.Tab("Classify a headline"):
            headline = gr.Textbox(label="Headline", placeholder=HEADLINE_EXAMPLES[0], lines=1)
            classify_button = gr.Button("Classify", variant="primary")
            label = gr.Markdown()
            probabilities = gr.Label(label="Class probabilities", num_top_classes=4)
            gr.Examples(examples=[[example] for example in HEADLINE_EXAMPLES], inputs=[headline], label="Examples")

            def on_classify(text: str):
                return classify_headline(text, classify_fn)

            classify_button.click(on_classify, [headline], [label, probabilities], api_name="classify")
            headline.submit(on_classify, [headline], [label, probabilities], api_name=False)

        with gr.Tab("About / limits"):
            gr.Markdown(ABOUT)
            with gr.Accordion("Documents indexed for RAG", open=False):
                gr.Markdown(documents_markdown())
    return demo


def warm_up() -> None:
    """Load the agent (graph client, document index) and the classifier in the background, so that the first
    visitor does not wait for them. Failures are only printed: the handlers report them per request."""

    def load() -> None:
        try:
            from app.agent import service  # pylint: disable=import-outside-toplevel

            service.warm_up()
        except Exception as error:  # pylint: disable=broad-exception-caught
            print(f"[app] agent warm-up failed: {type(error).__name__}: {error}", flush=True)
        try:
            default_classify(["warm up"])
        except Exception as error:  # pylint: disable=broad-exception-caught
            print(f"[app] classifier warm-up failed: {type(error).__name__}: {error}", flush=True)

    threading.Thread(target=load, daemon=True, name="warm-up").start()


def main() -> None:
    """Serve the app (the Space sets GRADIO_SERVER_NAME=0.0.0.0 and GRADIO_SERVER_PORT=7860)."""
    warm_up()
    demo = build_demo()
    demo.queue(default_concurrency_limit=CONCURRENCY, max_size=32)
    demo.launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        show_error=False,
    )


if __name__ == "__main__":
    main()
