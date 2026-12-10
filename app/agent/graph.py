"""LangGraph state graph of the scouting agent (document RAG routing added for the BDS project).

    START -> router --(out of scope / not covered / ambiguous name)--> END (refusal or clarifying question)
               |
               |--- route = documents --> documents --(no relevant passage)--> END (refusal)
               |                              |
               |--- route = both -----> documents --> planner                 (passages already in the context)
               |                                         |
               '--- route = graph ------------------> planner <-> tools      (large model with bound tools)
                                                         |
                            documents --(relevant)--> writer -> verifier -> END (structured `AgentAnswer`)

The router runs cheap deterministic rules first, then the small model, which also chooses the source: the graph
(facts and figures on players, clubs, transfers), the documents (rules and context) or both. Every tool call,
including the document search, counts in the budget of 6. The verifier is deterministic: it never trusts the LLM,
it checks every claim against the graph and the tool results of the trace, and a document claim against the very
passages retrieved in this run (its `Doc:` ids, its figures, article numbers and quotes).
"""

import json
import operator
import re
import time
import unicodedata
from typing import Annotated, Any, Iterable, Literal, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from app.agent.evidence import (
    EXACT_BELOW,
    GraphEvidence,
    number_is_supported,
    numbers_in_data,
    numbers_in_text,
)
from app.agent.names import is_second_team
from app.agent.scope import coverage_refusal, needs_documents, not_in_data_answer
from app.agent.tools import DOCUMENT_TOOL, ToolBox, ToolResult, evidence_from_rows, failure
from app.llm.client import get_chat_model, structured
from app.models.agent import AgentAnswer, Claim, Nature, ToolCall

MAX_TOOL_CALLS = 6
# Characters of tool results given to the writer (five passages and their neighbours are about 18,000 characters).
MAX_WRITER_CHARS = 40000
MAX_PLANNER_TURNS = 8
# Past this many seconds the planner stops calling tools and the writer answers with what it has, so that a
# question stays within a reasonable wait (the Space shows the answer only once it is complete).
MAX_PLANNING_SECONDS = 60.0
# The writer retries an empty draft only before this many seconds: a second writer call after a long planning
# phase would keep the user waiting too long.
MAX_RETRY_SECONDS = 75.0
DOC_PREFIX = "Doc:"
Route = Literal["graph", "documents", "both", "none"]

# Deterministic out-of-scope rules (checked before any LLM call): (pattern, reason shown to the user).
# They only catch unambiguous phrasings: a bare word that also names a club or a graph metric ("Paris" Saint-Germain,
# PageRank "score", a value that "drops") would refuse real questions. The router model catches the rest.
OUT_OF_SCOPE_RULES = [
    (
        r"\b(bet|bets|betting|odds|bookmakers?|wager\w*|gambl\w*|parier|paris sportifs?|pari sportif|"
        + r"cotes? (?:des|du|de) (?:paris|bookmakers?|match))\b",
        "Betting advice is out of scope: the agent only reports transfer, valuation and network facts.",
    ),
    (
        r"\b(scoreline|final score|match score|score of (?:the )?(?:match|game)|score of .{1,60}\b(?:against|vs\.?|"
        + r"versus)|who will win|which team will win|qui va gagner|r[ée]sultat du match|score (?:du|final))\b",
        "Match results and scores are out of scope: the graph holds transfers, not matches to come.",
    ),
    (
        r"\b(is [^?]{1,40} better than|who'?s better|better player|best player|worst player|overrated|underrated|"
        + r"world[- ]class|meilleur joueur|pire joueur|surcot[ée]|sous-cot[ée]|(?:son|quel|le) niveau|talented|"
        + r"is [^?]{1,40} (?:a )?good (?:player|footballer|signing)|est[- ]il bon|est bon)\b",
        "Judging a player's level is out of scope: the agent reports facts, predictions and rumours, not opinions.",
    ),
    (
        r"\b(delete|remove|detach|insert|modify|supprim\w*|efface\w*|modifi\w*|ajoute\w*|mets? [àa] jour|"
        + r"set the|set [^?.]{1,40}'s (?:market )?value|change the (?:value|data|graph|database)|"
        + r"drop (?:the|all|every|database|index|constraint)|update (?:the|all|every|his|her|their) "
        + r"(?:value|data|graph|database|record|transfer|rumour|player|club)s?)\b",
        "Changing the graph is not allowed: the agent is read-only.",
    ),
]

ROUTER_PROMPT = """You route questions for a football scouting assistant with two sources:
1. a Neo4j GRAPH (Transfermarkt data, 7 European leagues: Premier League, LaLiga, Serie A, Bundesliga, Ligue 1,
   Liga Portugal, Eredivisie, from the 2015/16 season): players, clubs, competitions, transfers and fees, market
   valuations, teammate links, ML predictions, press rumours;
2. DOCUMENTS: FIFA Regulations on the Status and Transfer of Players, FIFA Football Agent Regulations, UEFA Club
   Licensing and Financial Sustainability Regulations, and Wikipedia pages on the 7 leagues, transfer windows, loans,
   free transfers, the Bosman and Webster rulings, homegrown rules, agents, third-party ownership and the main clubs.
Set `route`: `graph` for facts and figures about players, clubs, transfers or values; `documents` for rules,
definitions, regulations, history and context; `both` when the question needs a figure AND a rule; `none` when
neither source can hold the answer. Set `decision` to `out_of_scope` (with a short reason) for: judging a player's
level or talent, betting or odds, match scores or results, any request to change data, or anything unrelated to
football. List in `entity_names` every player or club name exactly as written, only when route is graph or both."""

PLANNER_PROMPT = """You are a football scouting analyst. Answer only from tool results, never from memory.
Use the parameterised tools first: they are tested and their totals are right. Read their descriptions before
choosing; call `cypher_fallback` only for what no other tool covers (read-only, LIMIT <= 100).
Use at most {max_calls} tool calls in total. Known entities: {entities}. Stop calling tools once you have enough data.
Any number you will state must appear in a tool result: let the tools or the query compute totals and counts.
Fetch everything the question asks for: every figure (fees, totals, values, scores) AND who or what it is about
(player and club names with their ids), so that the answer can name them.
{documents}"""

PLANNER_DOCUMENTS_HINT = """This question also needs rules or context: passages from `search_documents` are
already in the conversation. Call `search_documents` again only with a sharper query (the rule alone, without
the graph part of the question) if they miss the point; use the graph tools for figures. When the rule applies to
a figure (a percentage of a fee), fetch that figure and the entities it belongs to: the writer does the arithmetic."""

WRITER_PROMPT = """Write the final answer to the user's question from the tool results below, and nothing else.
Return `answer` (the text the user reads) and `claims` (the same facts split into short checkable statements).
EVERY fact of the answer must also be a claim: an answer without claims is discarded, so whenever the tool results
hold anything relevant to the question, return at least one claim. For each claim:
- `nature` is `verified` for graph facts, `predicted` for results of `predicted_moves` (ML hypotheses),
  `rumour` for results of `rumours` (press, unconfirmed unless the status says confirmed). Never present a
  prediction or a rumour as a fact.
- `evidence_ids` are copied from the `evidence_ids` of the tool results (form `Label:id`). Cite the main entity of
  the claim too (the `Player:` or `Club:` id of the player or club it is about), not only the detail rows (a
  `Valuation:` or `Competition:` id). A claim taken from a document passage cites the passage id
  (`Doc:<doc_id>#<section>`) and has nature `verified`; name the document and the article in the claim text
  (e.g. "FIFA RSTP, Article 5: ...").
- a claim that applies a rule from a passage to a figure from the graph (e.g. a percentage of a transfer fee) cites
  BOTH the `Doc:` id and the graph id of that figure, and states the calculation ("X% of EUR <fee> =
  EUR <result>", with the real figures).
- copy every number exactly as it appears in the tool results; a rule must be stated as the passage states it.
- never use your own knowledge: what the tool results do not say is not in our data.
Be specific, never vague. The `answer` (2 to 6 sentences, or a short list) states the key figures themselves: totals,
fees, market values, scores of a ranking, percentages, caps, thresholds, limits, counts, durations, dates and years,
article numbers, and the names of the players and clubs they are about. For a ranking or a list, give each item
with its figure. For a rule, give every case or category the passage distinguishes with its own figure, threshold
and exception (e.g. "A% up to threshold T, B% above T"). For a ruling, a case or an event, give its year or date and
who decided it when the passage says so. A passage marked `context_of` continues the passage it follows: read them
together.
Results of `similar_players` mean shared teammate circles (same squads), not the same position or style: say so.
If the results do not answer the question, return no claim and say so in one sentence."""

WRITER_RETRY = """Your draft has no claim, but the tool results above contain data on this question (ids: {ids}).
Write the answer again: every fact as a claim citing the `evidence_ids` it comes from, with the exact figures.
Return no claim when these results do not hold what the question asks (e.g. a figure such as a salary or a date
the results do not contain): never replace the asked fact with another fact about the same player or club."""


class RouteDecision(BaseModel):
    """Structured output of the router."""

    decision: Literal["answer", "out_of_scope"] = "answer"
    route: Route = "graph"
    reason: str = ""
    entity_names: list[str] = Field(default_factory=list)


class AgentDraft(BaseModel):
    """Structured output of the writer, before verification."""

    answer: str = ""
    claims: list[Claim] = Field(default_factory=list)


class AgentState(TypedDict, total=False):
    """State shared by the nodes. `trace` and `results` accumulate across nodes."""

    question: str
    route: Route
    entities: list[dict[str, Any]]
    messages: list[BaseMessage]
    tool_calls: int
    planner_turns: int
    started: float
    results: Annotated[list[ToolResult], operator.add]
    trace: Annotated[list[ToolCall], operator.add]
    draft: AgentDraft
    final: AgentAnswer


def out_of_scope_reason(question: str) -> str | None:
    """Reason to refuse `question` from the deterministic rules, None when they do not apply."""
    lowered = question.lower()
    for pattern, reason in OUT_OF_SCOPE_RULES:
        if re.search(pattern, lowered):
            return reason
    return None


def trace_step(result: ToolResult, arguments: dict[str, Any]) -> ToolCall:
    """Turn a tool result into one line of the trace."""
    if result.error:
        return ToolCall(tool=result.tool, arguments=arguments, succeeded=False, summary=result.error)
    summary = f"{result.nature}: {len(result.evidence_ids)} evidence id(s)"
    return ToolCall(tool=result.tool, arguments=arguments, succeeded=True, summary=summary)


def expected_nature(evidence_ids: list[str], seen: dict[str, set[str]]) -> Nature:
    """Nature a claim must carry given where its evidence came from: rumour > predicted > verified."""
    natures: set[str] = set()
    for evidence in evidence_ids:
        label = evidence.split(":", 1)[0]
        if label in ("Rumour", "Article"):
            natures.add("rumour")
        elif label.startswith("PREDICTED_"):
            natures.add("predicted")
        elif "verified" not in seen.get(evidence, set()):
            natures |= seen.get(evidence, set())
    if "rumour" in natures:
        return "rumour"
    if "predicted" in natures:
        return "predicted"
    return "verified"


class ScoutAgent:
    """Router, planner, tools, writer and evidence verifier wired as a LangGraph graph."""

    def __init__(self, tools: ToolBox, small_model=None, large_model=None, evidence: GraphEvidence | None = None):
        self.tools = tools
        self.small_model = small_model
        self.large_model = large_model
        self.evidence = evidence
        self.graph = self._build()

    # ---------- public ----------

    def ask(self, question: str) -> AgentAnswer:
        """Answer `question`; every claim carries its nature and evidence, and the trace lists each tool call."""
        return self.run(question)["final"]

    def run(self, question: str) -> dict[str, Any]:
        """Run the graph and return its final state: `final` (the answer), `route`, `results` (tool results)."""
        return self.graph.invoke(
            {"question": question, "tool_calls": 0, "planner_turns": 0, "started": time.monotonic(),
             "results": [], "trace": [], "route": "graph"}
        )

    # ---------- wiring ----------

    def _build(self):
        """Compile the state graph."""
        graph = StateGraph(AgentState)
        graph.add_node("router", self._router)
        graph.add_node("documents", self._documents)
        graph.add_node("planner", self._planner)
        graph.add_node("tools", self._tools)
        graph.add_node("writer", self._writer)
        graph.add_node("verifier", self._verifier)
        graph.add_edge(START, "router")
        graph.add_conditional_edges("router", self._after_router)
        graph.add_conditional_edges("documents", self._after_documents)
        graph.add_conditional_edges("planner", self._after_planner)
        graph.add_edge("tools", "planner")
        graph.add_edge("writer", "verifier")
        graph.add_edge("verifier", END)
        return graph.compile()

    def _small(self):
        """Small model (routing), built lazily so that tests can inject one."""
        if self.small_model is None:
            self.small_model = get_chat_model("small")
        return self.small_model

    def _large(self):
        """Large model (planning and writing), built lazily."""
        if self.large_model is None:
            self.large_model = get_chat_model("large")
        return self.large_model

    def _graph_evidence(self) -> GraphEvidence:
        """Evidence checker bound to the database of the services."""
        if self.evidence is None:
            self.evidence = GraphEvidence(self.tools.players.client)
        return self.evidence

    # ---------- nodes ----------

    def _router(self, state: AgentState) -> dict[str, Any]:  # pylint: disable=too-many-locals
        """Refuse out-of-scope questions, ask for precision on ambiguous names, resolve the others."""
        question = state["question"]
        names: list[str] = []
        route: Route = "graph"
        reason = out_of_scope_reason(question) or coverage_refusal(question)
        if reason is None:
            decision = self._route(question)
            route = self._choose_route(decision.route, question)
            if decision.decision == "out_of_scope":
                reason = decision.reason or "This question is outside the scope of the transfer graph."
            elif route == "none":
                reason = not_in_data_answer(question)
            names = decision.entity_names
        if reason is not None:
            return {"final": AgentAnswer(answer=reason, refused=True), "route": "none"}
        if route == "documents":
            return {"route": route}

        entities, results, trace, questions = [], [], [], []
        for name in names[:4]:
            result = self.tools.run("resolve_entity", {"name": name})
            results.append(result)
            trace.append(trace_step(result, {"name": name}))
            if result.error or not result.data:
                continue
            chosen = pick_match(name, result.data)
            if chosen is None:
                options = ", ".join(f"{m['name']} ({m['kind']} {m['id']})" for m in result.data[:5])
                questions.append(f"Which '{name}' do you mean: {options}?")
            else:
                entities.append(chosen)
        if questions:
            final = AgentAnswer(answer=" ".join(questions), trace=trace, needs_clarification=True)
            return {"final": final, "results": results, "trace": trace, "route": route}
        return {"entities": entities, "results": results, "trace": trace, "route": route}

    def _choose_route(self, proposed: Route, question: str) -> Route:
        """Final route: the model's choice, widened to `both` when a graph question also asks about rules, and
        narrowed to the graph when no document index is wired in (the pre-BDS behaviour)."""
        if not self.tools.has_documents:
            return "graph" if proposed in ("documents", "both") else proposed
        if proposed == "graph" and needs_documents(question):
            return "both"
        return proposed

    def _after_router(self, state: AgentState) -> str:
        """Stop on a refusal or clarification, else go to the source(s) of the route."""
        if "final" in state:
            return END
        return "documents" if state.get("route") in ("documents", "both") else "planner"

    def _documents(self, state: AgentState) -> dict[str, Any]:
        """Search the documents with the question itself (one tool call, no LLM needed to plan it)."""
        arguments = {"query": state["question"], "k": 5}
        result = self.tools.run(DOCUMENT_TOOL, arguments)
        update: dict[str, Any] = {
            "results": [result], "trace": [trace_step(result, arguments)], "tool_calls": state.get("tool_calls", 0) + 1
        }
        if state.get("route") == "both":
            call_id = "documents-0"
            update["messages"] = self._planner_messages(state) + [
                AIMessage(content="", tool_calls=[{"name": DOCUMENT_TOOL, "args": arguments, "id": call_id}]),
                ToolMessage(content=result.to_message(), tool_call_id=call_id, name=DOCUMENT_TOOL),
            ]
        elif result.error or not result.evidence_ids:
            update["final"] = AgentAnswer(
                answer=not_in_data_answer(state["question"], documents_searched=True),
                trace=state.get("trace", []) + update["trace"],
                refused=True,
            )
        return update

    def _after_documents(self, state: AgentState) -> str:
        """Documents only: write from the passages (or stop when none is relevant). Both: plan the graph part."""
        if "final" in state:
            return END
        return "planner" if state.get("route") == "both" else "writer"

    def _route(self, question: str) -> RouteDecision:
        """Routing decision of the small model; the large model takes over if the small one fails or times out
        (the evaluation found a question on which the small NanoGPT model hangs every time)."""
        messages = [SystemMessage(ROUTER_PROMPT), HumanMessage(question)]
        try:
            return structured(self._small(), RouteDecision).invoke(messages)
        except Exception:  # pylint: disable=broad-exception-caught
            return structured(self._large(), RouteDecision).invoke(messages)

    def _planner_messages(self, state: AgentState) -> list[BaseMessage]:
        """System prompt and question that open the planner conversation."""
        hint = PLANNER_DOCUMENTS_HINT if state.get("route") == "both" else ""
        return [
            SystemMessage(
                PLANNER_PROMPT.format(
                    max_calls=MAX_TOOL_CALLS,
                    entities=json.dumps(state.get("entities", []), ensure_ascii=False),
                    documents=hint,
                )
            ),
            HumanMessage(state["question"]),
        ]

    def _planner(self, state: AgentState) -> dict[str, Any]:
        """Let the large model choose the next tool calls (graph tools, plus the document search on `both`)."""
        messages = state.get("messages") or self._planner_messages(state)
        names = set(self.tools.graph_specs())
        if state.get("route") == "both":
            names.add(DOCUMENT_TOOL)
        model = self._large().bind_tools(self.tools.as_langchain_tools(names))
        reply = model.invoke(messages)
        return {"messages": messages + [reply], "planner_turns": state.get("planner_turns", 0) + 1}

    def _after_planner(self, state: AgentState) -> str:
        """Go to the tools while the model asks for some and the budget allows it, else write."""
        last = state["messages"][-1]
        wants_tools = isinstance(last, AIMessage) and bool(last.tool_calls)
        within_budget = state.get("tool_calls", 0) < MAX_TOOL_CALLS
        # The first round of tools always runs: a slow model can spend most of the budget on its first turn.
        elapsed = time.monotonic() - state.get("started", time.monotonic())
        within_time = elapsed < MAX_PLANNING_SECONDS or state.get("tool_calls", 0) == 0
        if wants_tools and within_budget and within_time and state.get("planner_turns", 0) < MAX_PLANNER_TURNS:
            return "tools"
        return "writer"

    def _tools(self, state: AgentState) -> dict[str, Any]:
        """Run the requested tool calls (beyond the budget they are skipped and traced as such)."""
        used = state.get("tool_calls", 0)
        replies, results, trace = [], [], []
        for call in state["messages"][-1].tool_calls:
            arguments = call.get("args", {})
            if used >= MAX_TOOL_CALLS:
                result = failure(call["name"], f"tool budget of {MAX_TOOL_CALLS} calls exhausted")
            else:
                result = self.tools.run(call["name"], arguments)
                used += 1
                results.append(result)
            trace.append(trace_step(result, arguments))
            replies.append(ToolMessage(content=result.to_message(), tool_call_id=call["id"], name=call["name"]))
        return {"messages": state["messages"] + replies, "tool_calls": used, "results": results, "trace": trace}

    def _writer(self, state: AgentState) -> dict[str, Any]:
        """Turn the tool results into a structured draft."""
        results = [result.model_dump() for result in state.get("results", []) if not result.error]
        payload = json.dumps(
            {"question": state["question"], "entities": state.get("entities", []), "tool_results": results},
            default=str,
            ensure_ascii=False,
        )
        messages: list[BaseMessage] = [SystemMessage(WRITER_PROMPT), HumanMessage(payload[:MAX_WRITER_CHARS])]
        writer = structured(self._large(), AgentDraft)
        try:
            draft = writer.invoke(messages)
        except Exception:  # pylint: disable=broad-exception-caught
            # A malformed draft (invalid JSON, wrong schema) is asked for once more; if it fails again the draft
            # is empty and the verifier refuses, rather than the whole question failing with an error.
            try:
                draft = writer.invoke(messages)
            except Exception:  # pylint: disable=broad-exception-caught
                draft = AgentDraft()
        evidence = [e for result in state.get("results", []) if not result.error and result.tool != "resolve_entity"
                    for e in result.evidence_ids]
        elapsed = time.monotonic() - state.get("started", time.monotonic())
        if not draft.claims and evidence and elapsed < MAX_RETRY_SECONDS:
            # The evaluation saw the writer return an empty claim list (or put everything in `answer`) on results
            # that did answer the question: the verifier then refuses. One retry that names the evidence fixes it;
            # the verifier still checks whatever comes back.
            retry = WRITER_RETRY.format(ids=", ".join(list(dict.fromkeys(evidence))[:12]))
            messages += [AIMessage(content=draft.model_dump_json()), HumanMessage(retry)]
            try:
                second = writer.invoke(messages)
            except Exception:  # pylint: disable=broad-exception-caught
                second = draft
            draft = second if second.claims else draft
        return {"draft": draft}

    def _verifier(self, state: AgentState) -> dict[str, Any]:  # pylint: disable=too-many-locals
        """Keep a claim only if its evidence exists, was returned by a tool, its numbers come from the
        tool results (or the question) and its nature matches the tools its evidence came from."""
        draft: AgentDraft = state["draft"]
        seen, known_numbers = collect_support(state)
        passages = collect_passages(state)
        question_numbers = set(numbers_in_text(state["question"]))
        graph_results = [result for result in state.get("results", [])
                         if not result.error and result.tool != DOCUMENT_TOOL and result.evidence_ids]
        claims = [
            complete_evidence(claim, seen, state.get("entities", []), passages, graph_results)
            for claim in draft.claims
        ]
        draft = draft.model_copy(update={"claims": claims})
        cited = {evidence for claim in draft.claims for evidence in claim.evidence_ids}
        graph_cited = {evidence for evidence in cited if not evidence.startswith(DOC_PREFIX)}
        existing = self._graph_evidence().existing(graph_cited) if graph_cited else set()
        existing |= {e for e in cited if e.startswith(DOC_PREFIX) and cited_passages(e, passages)}

        kept, removed = [], []
        for claim in draft.claims:
            reason = claim_problem(claim, seen, existing, known_numbers, passages, question_numbers)
            if reason is None:
                kept.append(claim)
            else:
                removed.append(claim.model_copy(update={"removal_reason": reason}))
        trace = state.get("trace", [])
        if not kept:
            # Nothing verifiable: a fixed refusal, never the writer's free text (it could hold invented facts).
            searched = any(step.tool == DOCUMENT_TOOL for step in trace)
            answer = not_in_data_answer(state["question"], documents_searched=searched)
            if removed:
                answer += f" ({len(removed)} unsupported claim(s) removed by the verifier.)"
            return {"final": AgentAnswer(answer=answer, removed_claims=removed, trace=trace, refused=True)}
        answer = draft.answer.strip()
        prose_numbers = known_numbers | {value for claim in kept for value in claim_numbers(claim, passages)}
        unsupported_prose = any(not number_is_supported(value, prose_numbers) for value in numbers_in_text(answer))
        # The evaluation found summaries that dropped the very figures the claims state ("league X brings the most
        # money", without the amount): the verified claims then become the answer.
        if removed or not answer or unsupported_prose or missing_key_figures(answer, kept):
            answer = render_answer(kept, removed)
        final = AgentAnswer(answer=answer, claims=kept, removed_claims=removed, trace=trace)
        return {"final": final}


def collect_support(state: AgentState) -> tuple[dict[str, set[str]], set[float]]:
    """Evidence ids returned by successful tools (with the natures of those tools) and every known number."""
    results = [result for result in state.get("results", []) if not result.error]
    seen: dict[str, set[str]] = {}
    for result in results:
        for evidence in result.evidence_ids:
            seen.setdefault(evidence, set()).add(result.nature)
    numbers = numbers_in_data([result.data for result in results]) | set(numbers_in_text(state["question"]))
    return seen, numbers


def collect_passages(state: AgentState) -> dict[str, str]:
    """Text of every passage retrieved in this run, by citation id (document, section and text, lower-cased)."""
    passages: dict[str, str] = {}
    for result in state.get("results", []):
        if result.error or result.tool != DOCUMENT_TOOL or not isinstance(result.data, dict):
            continue
        for passage in result.data.get("passages", []):
            text = f"{passage.get('document', '')}\n{passage.get('section', '')}\n{passage.get('text', '')}"
            passages[passage["id"]] = text
    return passages


_DETAIL_OWNER = re.compile(r"^Valuation:(\d+)-")
_PERCENT = re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:%|per\s*cent\b|percent\b)", re.IGNORECASE)
_LONG_INTEGER = re.compile(r"(?<![\w.,])(\d{5,})(?![\w.,])")


def fold(text: str) -> str:
    """Case- and accent-insensitive form of a name or a sentence (typographic apostrophes made plain)."""
    decomposed = unicodedata.normalize("NFKD", text.replace("’", "'"))
    return "".join(char for char in decomposed if not unicodedata.combining(char)).casefold()


def complete_evidence(claim: Claim, seen: dict[str, set[str]], entities: list[dict[str, Any]],
                      passages: dict[str, str], graph_results: list[ToolResult]) -> Claim:
    """Add to a claim the evidence ids its own content points to, when a tool returned them in this run.

    - the owner of a detail id (`Valuation:123-2024-06-07` is about `Player:123`) and every resolved entity
      the claim names: the answer then cites the player or club itself, not only its rows;
    - for a document claim that states an amount taken from the graph (a rule applied to a transfer fee), the
      graph ids of the row holding that amount (or the amount the cited percentage is taken of), so that the claim
      is checked as the mixed claim it is instead of being removed for a figure "not in the passage".
    Nothing is added that no tool returned; the verifier then checks the claim as usual.
    """
    ids = list(claim.evidence_ids)
    graph_ids = [evidence for evidence in ids if not evidence.startswith(DOC_PREFIX)]
    added: list[str] = []
    if graph_ids:
        for evidence in graph_ids:
            owner = _DETAIL_OWNER.match(evidence)
            if owner:
                added.append(f"Player:{owner.group(1)}")
        text = fold(claim.text)
        for entity in entities:
            name, kind = str(entity.get("name") or ""), str(entity.get("kind") or "")
            if name and kind and fold(name) in text:
                added.append(f"{kind.capitalize()}:{entity.get('id')}")
    elif ids and graph_results:
        added += graph_ids_for_amounts(claim, passages, graph_results)
    added = [evidence for evidence in dict.fromkeys(added) if evidence in seen and evidence not in ids]
    if not added:
        return claim
    # The main entity goes first: the sources list follows the order of the ids.
    entity_first = [e for e in added if e.split(":", 1)[0] in ("Player", "Club")]
    return claim.model_copy(update={"evidence_ids": entity_first + ids + [e for e in added if e not in entity_first]})


def graph_ids_for_amounts(claim: Claim, passages: dict[str, str], graph_results: list[ToolResult]) -> list[str]:
    """Graph ids proving the amounts (>= 10,000) a document-only claim states and its passages do not.

    Empty when the claim states no such amount, or when one of them is in no graph row either (the claim is then
    left as it is and the verifier removes it). Small numbers are never matched: a count of 3 in some row must not
    make a rule's "3" look supported.
    """
    allowed = claim_numbers(claim, passages)
    amounts = [value for value in numbers_in_text(rule_figures_text(claim.text))
               if not number_is_supported(value, allowed)]
    if not amounts or any(abs(value) < EXACT_BELOW for value in amounts):
        return []
    percents = percent_figures(text for evidence in claim.evidence_ids for text in cited_passages(evidence, passages))
    # Only a calculation qualifies: every such amount is a cited percentage of a graph amount, or that amount
    # itself. A graph figure merely restated as part of a rule ("the cap is 12 M€") stays unsupported.
    graph_numbers = numbers_in_data([result.data for result in graph_results])
    applied = applied_figures(amounts, percents, graph_numbers)
    if percents & percent_figures([claim.text]):
        # "up to X% of the EUR <fee>": the claim applies a cited percentage to a graph amount it names.
        applied |= {value for value in amounts if number_is_supported(value, graph_numbers)}
    if any(not number_is_supported(value, applied) for value in amounts):
        return []
    found: list[str] = []
    for value in amounts:
        targets = [value] + [value * 100 / percent for percent in percents if percent]
        ids = next((ids for result in graph_results if (ids := ids_of_value(targets, result))), None)
        if ids is None:
            return []
        found += ids
    return found


def ids_of_value(targets: list[float], result: ToolResult) -> list[str]:
    """Evidence ids of the first row of `result` holding one of `targets` (the result's first ids if no row
    carries ids of its own); empty when no number of the result matches."""
    rows: list[dict[str, Any]] = []

    def walk(data: Any) -> None:
        if isinstance(data, dict):
            rows.append(data)
            for value in data.values():
                walk(value)
        elif isinstance(data, list):
            for value in data:
                walk(value)

    walk(result.data)
    for row in rows:
        scalars = {key: value for key, value in row.items() if not isinstance(value, (dict, list))}
        numbers = numbers_in_data(scalars)
        if any(number_is_supported(target, numbers) for target in targets):
            own = [evidence for evidence in evidence_from_rows(scalars) if evidence in result.evidence_ids]
            return own or result.evidence_ids[:3]
    return []


def percent_figures(texts: Iterable[str]) -> set[float]:
    """Percentages stated in `texts` ("10%", "10 per cent")."""
    return {float(raw.replace(",", ".")) for text in texts for raw in _PERCENT.findall(text)}


def applied_figures(values: list[float], percents: set[float], bases: set[float]) -> set[float]:
    """Values that are a cited percentage of a known amount, with that amount (10% of 50M -> 5M and 50M)."""
    found: set[float] = set()
    for value in values:
        for percent in percents:
            if not percent:
                continue
            base = value * 100 / percent
            if abs(base) >= EXACT_BELOW and number_is_supported(base, bases):
                found |= {value, base}
    return found


def key_figures(text: str) -> list[float]:
    """Figures an answer must not drop: percentages and amounts of at least 10,000 (not counts or dates)."""
    text = rule_figures_text(text)
    return [float(raw.replace(",", ".")) for raw in _PERCENT.findall(text)] + [
        value for value in numbers_in_text(text) if abs(value) >= EXACT_BELOW
    ]


def missing_key_figures(answer: str, claims: list[Claim]) -> bool:
    """True when the prose drops every key figure of some kept claim (a summary may skip the intermediate points
    of a long series, not all the figures of a fact: "league X pays the most" without the amount)."""
    stated = set(numbers_in_text(answer))
    for claim in claims:
        figures = key_figures(claim.text)
        if figures and not any(number_is_supported(value, stated) for value in figures):
            return True
    return False


def cited_passages(evidence: str, passages: dict[str, str]) -> list[str]:
    """Texts a `Doc:` id points to among the retrieved passages: the passage itself, or every retrieved part of
    a section cited without its part suffix (`Doc:x#article-5` for `Doc:x#article-5-part2`)."""
    if evidence in passages:
        return [passages[evidence]]
    return [text for key, text in passages.items() if key.startswith(f"{evidence}-part")]


def claim_numbers(claim: Claim, passages: dict[str, str]) -> set[float]:
    """Numbers stated by the passages a claim cites (with their scales, as `numbers_in_text` reads them)."""
    found: set[float] = set()
    for evidence in claim.evidence_ids:
        for text in cited_passages(evidence, passages):
            stated = rule_figures_text(text)
            found |= set(numbers_in_text(stated)) | numbers_in_data(stated)
    return found


def rule_figures_text(text: str) -> str:
    """`text` without paragraph numbers ("4. Players may..."), enumerators ("(b)") and article or annex
    references: those are structure, not figures a rule states (article numbers are checked on their own)."""
    text = _PARAGRAPH_NUMBER.sub(" ", text)
    text = _ENUMERATOR.sub(" ", text)
    return _STRUCTURE_REF.sub(" ", text)


_ARTICLE_REF = re.compile(r"\b(?:article|art\.)\s*(\d+[a-z]*)", re.IGNORECASE)
_QUOTE = re.compile(r"[\"“]([^\"”]{12,})[\"”]")
_PARAGRAPH_NUMBER = re.compile(r"^\s*\d+[a-z]?\.(?=\s)", re.MULTILINE)
_ENUMERATOR = re.compile(r"\((?:\d{1,2}|[a-z]|[ivx]{1,4})\)", re.IGNORECASE)
_STRUCTURE_REF = re.compile(
    r"\b(?:articles?|art\.|annexe?s?|paragraphs?|par\.|chapters?|sections?)\s*\d+[a-z]*"
    + r"(?:\s*(?:,|and|or|to|-)\s*\d+[a-z]*)*(?:\s*(?:paragraph|par\.)\s*\d+[a-z]*)?",
    re.IGNORECASE,
)
# Spelled-out counts and durations checked in document claims ("one" is too common in prose to check).
NUMBER_WORDS = {
    word: float(value)
    for value, word in enumerate(
        "two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
        "eighteen nineteen twenty".split(),
        start=2,
    )
}
_NUMBER_WORD = re.compile(rf"\b({'|'.join(NUMBER_WORDS)})\b")


def document_problem(  # pylint: disable=too-many-locals
    claim: Claim, passages: dict[str, str], graph_numbers: set[float], question_numbers: set[float]
) -> str | None:
    """Why a claim citing document passages is not supported by them, or None.

    Its `Doc:` ids must be passages retrieved in this run; every figure must appear in the cited passages (or in
    the graph results when the claim also cites graph ids, or in the question); every article number and every
    quotation must appear in the cited passages.
    """
    doc_ids = [evidence for evidence in claim.evidence_ids if evidence.startswith(DOC_PREFIX)]
    texts = [text for evidence in doc_ids for text in cited_passages(evidence, passages)]
    corpus = re.sub(r"\s+", " ", "\n".join(texts)).lower()
    allowed = claim_numbers(claim, passages)
    mixed = len(doc_ids) < len(claim.evidence_ids)
    if mixed:
        # A document-only claim states a rule: a figure taken from the question ("can a loan last 5 years?")
        # or from the graph must not become part of that rule. Mixed claims may combine both sources.
        allowed |= graph_numbers | question_numbers
    # A rule applied to an amount ("10% of EUR 50M = EUR 5M") is a calculation, not a figure of the rule: the result
    # and its base are accepted when the percentage is in the cited passages and the base is a known amount (from
    # the graph for a mixed claim, from the question for a document-only one).
    figures_stated = numbers_in_text(rule_figures_text(claim.text))
    percents = percent_figures(texts)
    bases = graph_numbers | question_numbers if mixed else question_numbers
    allowed |= applied_figures(figures_stated, percents, bases)
    if percents & percent_figures([claim.text]):
        allowed |= {value for value in figures_stated
                    if abs(value) >= EXACT_BELOW and number_is_supported(value, bases)}
    articles = [ref for ref in _ARTICLE_REF.findall(claim.text) if not re.search(rf"\barticle\s+{ref}\b", corpus,
                                                                                    re.IGNORECASE)]
    if articles:
        return f"article(s) not found in the cited passages: {', '.join(articles)}"
    figures = rule_figures_text(claim.text)
    unsupported = [value for value in numbers_in_text(figures) if not number_is_supported(value, allowed)]
    if unsupported:
        return f"number(s) not found in the cited passages: {', '.join(format_number(v) for v in unsupported)}"
    # Regulations spell small numbers out ("a maximum of three clubs"): a spelled number in the claim must appear
    # in the passages, as a word or as digits.
    words = [word for word in _NUMBER_WORD.findall(claim.text.lower())
             if not re.search(rf"\b{word}\b", corpus) and not number_is_supported(NUMBER_WORDS[word], allowed)]
    if words:
        return f"number(s) not found in the cited passages: {', '.join(words)}"
    quotes = [quote for quote in _QUOTE.findall(claim.text) if re.sub(r"\s+", " ", quote).lower() not in corpus]
    if quotes:
        return f"quotation not found in the cited passages: {quotes[0][:60]!r}"
    return None


def pick_match(name: str, matches: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The match a name refers to, or None when several candidates are too close to choose.

    A first team wins over its youth and reserve teams unless the question names one of them: on the real graph
    "Benfica" also matches Benfica B, U19, U23 and U17, and the user means the first team.
    """
    if not is_second_team(name):
        first_teams = [match for match in matches if match.get("kind") != "club" or not is_second_team(match["name"])]
        matches = first_teams or matches
    exact = [match for match in matches if match["name"].casefold() == name.strip().casefold()]
    if len(exact) == 1:
        return exact[0]
    top = matches[0]
    close = [match for match in matches[1:] if match["score"] >= 0.75 * top["score"]]
    return None if close or len(exact) > 1 else top


def claim_problem(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-return-statements
    claim: Claim,
    seen: dict[str, set[str]],
    existing: set[str],
    numbers: set[float],
    passages: dict[str, str] | None = None,
    question_numbers: set[float] | None = None,
) -> str | None:
    """Why a claim must be removed, or None when it is supported."""
    if not claim.evidence_ids:
        return "no evidence id"
    passages = passages or {}
    documents = [evidence for evidence in claim.evidence_ids if evidence.startswith(DOC_PREFIX)]
    not_retrieved = [evidence for evidence in documents if not cited_passages(evidence, passages)]
    if not_retrieved:
        return f"document passage not retrieved in this run: {', '.join(not_retrieved)}"
    missing = [evidence for evidence in claim.evidence_ids if evidence not in existing and evidence not in documents]
    if missing:
        return f"evidence not found in the graph: {', '.join(missing)}"
    unseen = [evidence for evidence in claim.evidence_ids if evidence not in seen and evidence not in documents]
    if unseen:
        return f"evidence not returned by any tool: {', '.join(unseen)}"
    if documents:
        problem = document_problem(claim, passages, numbers, question_numbers or set())
        if problem:
            return problem
        return None if claim.nature == "verified" else f"nature is {claim.nature!r} but documents state rules or facts"
    unsupported = [value for value in numbers_in_text(claim.text) if not number_is_supported(value, numbers)]
    if unsupported:
        return f"number(s) not found in any tool result: {', '.join(format_number(value) for value in unsupported)}"
    expected = expected_nature(claim.evidence_ids, seen)
    if claim.nature != expected:
        return f"nature is {claim.nature!r} but the evidence comes from {expected!r} sources"
    return None


def format_number(value: float) -> str:
    """`12000000.0` -> `12,000,000`, `0.42` -> `0.42`."""
    return f"{value:,.0f}" if value.is_integer() else f"{value:g}"


def render_answer(kept: list[Claim], removed: list[Claim]) -> str:
    """Rebuild the answer from the verified claims only, labelling predictions and rumours."""
    labels = {"verified": "", "predicted": "[prediction] ", "rumour": "[rumour] "}
    lines = [f"{labels[claim.nature]}{readable_amounts(claim.text)}" for claim in kept]
    if not lines:
        lines.append("I could not find verifiable information in the graph to answer this question.")
    if removed:
        lines.append(f"({len(removed)} unsupported claim(s) removed by the verifier.)")
    return " ".join(lines)


def readable_amounts(text: str) -> str:
    """`EUR140000000` -> `EUR140,000,000` (thousands separators on long bare integers, the value is unchanged)."""
    return _LONG_INTEGER.sub(lambda match: f"{int(match.group(1)):,}", text)
