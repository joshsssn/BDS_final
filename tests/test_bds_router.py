"""BDS project: routing between the graph and the documents, document citations, refusals and LLM robustness.

No network and no LLM: the models are scripted `FakeChatModel`s, the graph services are the fakes of
`tests/test_d_agent.py` and the document search is a fake over three passages.
"""

# pylint: disable=unused-argument  # fake `_generate` methods keep the signature they replace

from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.agent import service
from app.agent.graph import AgentDraft, RouteDecision, ScoutAgent, claim_problem, cited_passages
from app.agent.scope import coverage_refusal, needs_documents, not_in_data_answer, scope_reason
from app.agent.tools import DOCUMENT_TOOL, ToolBox
from app.config import get_settings
from app.llm import client as llm
from app.llm.client import FakeChatModel, parse_json_object, recover_tool_calls, tool_call
from app.models.agent import Claim
from tests.test_d_agent import FakeClubs, FakeEvidence, FakeGds, FakePlayers, FakeRumours

ARTICLE_5 = "Doc:fifa_rstp_2025#article-5"
ARTICLE_5_PART2 = "Doc:fifa_rstp_2025#article-5-part2"
LOAN = "Doc:wiki_loan_sports#association-football"
RSTP = "FIFA Regulations on the Status and Transfer of Players (July 2025 edition)"
RSTP_URL = "https://digitalhub.fifa.com/rstp.pdf"

PASSAGES = [
    {
        "chunk_id": "fifa_rstp_2025#article-5", "doc_id": "fifa_rstp_2025", "title": RSTP,
        "section": "Article 5 Registration", "source_url": RSTP_URL, "score": 0.86, "dense_score": 0.81,
        "text": "3. A player may only be registered with one club at a time.\n4. Players may be registered with a "
        "maximum of three clubs during one season. During this period, a player is only eligible to play official "
        "matches for two clubs.",
    },
    {
        "chunk_id": "fifa_rstp_2025#article-5-part2", "doc_id": "fifa_rstp_2025", "title": RSTP,
        "section": "Article 5 Registration", "source_url": RSTP_URL, "score": 0.80, "dense_score": 0.74,
        "text": "5. Under all circumstances, due consideration must be given to the sporting integrity of the "
        "competition.",
    },
    {
        "chunk_id": "wiki_loan_sports#association-football", "doc_id": "wiki_loan_sports", "title": "Loan (sports)",
        "section": "Association football", "source_url": "https://en.wikipedia.org/wiki/Loan_(sports)",
        "score": 0.70, "dense_score": 0.66,
        "text": "A loan lasts at least the period between two registration periods and at most one year.",
    },
]


class FakeDocuments:
    """Document search over `PASSAGES` (or any list), recording the queries."""

    def __init__(self, passages: list[dict[str, Any]] | None = None):
        self.passages = PASSAGES if passages is None else passages
        self.queries: list[str] = []

    def __call__(self, query: str, k: int) -> list[dict[str, Any]]:
        self.queries.append(query)
        return [dict(passage, citation=f"Doc:{passage['chunk_id']}") for passage in self.passages[:k]]


def make_agent(router_script=None, large_script=None, documents: FakeDocuments | None | bool = True):
    """Agent on the fake graph and the fake documents (`documents=None`: no document index)."""
    docs = FakeDocuments() if documents is True else documents
    tools = ToolBox(FakePlayers(), FakeClubs(), FakeGds(), FakeRumours(), documents=docs, min_document_score=0.62)
    small = FakeChatModel(script=list(router_script or []))
    large = FakeChatModel(script=list(large_script or []))
    agent = ScoutAgent(tools, small_model=small, large_model=large, evidence=FakeEvidence())
    return agent, small, large, docs


def registration_claim(evidence: str = ARTICLE_5, text: str | None = None, nature: str = "verified") -> Claim:
    """The proposal's rule claim (FIFA RSTP Article 5)."""
    text = text or ("FIFA RSTP, Article 5: a player may be registered with a maximum of three clubs during one "
                    "season, but may play official matches for only two of them.")
    return Claim(text=text, nature=nature, evidence_ids=[evidence])


# ---------- routing ----------


def test_documents_route_searches_once_and_writes_without_planning():
    claim = registration_claim()
    agent, small, large, docs = make_agent(
        [RouteDecision(route="documents")],
        [AgentDraft(answer="Yes, up to three clubs, but official matches for only two (FIFA RSTP Article 5).",
                    claims=[claim])],
    )
    state = agent.run("Can a player be registered with three clubs in one season?")
    answer = state["final"]
    assert state["route"] == "documents" and not answer.refused
    assert answer.claims == [claim] and answer.removed_claims == []
    assert [step.tool for step in answer.trace] == [DOCUMENT_TOOL]  # no entity resolution, no graph tool
    assert docs.queries == ["Can a player be registered with three clubs in one season?"]
    assert len(small.calls) == 1 and len(large.calls) == 1  # router + writer: no planner turn at all
    assert ARTICLE_5 in large.calls[0][-1].content  # the writer sees the passage ids


def test_graph_route_never_offers_the_document_tool():
    agent, _, large, docs = make_agent(
        [RouteDecision(route="graph", entity_names=["Lucas Marchand"])],
        [tool_call("value_trend", player_id=1), AIMessage("enough"), AgentDraft()],
    )
    state = agent.run("How did Lucas Marchand's market value evolve?")
    assert state["route"] == "graph" and docs.queries == []
    assert "value_trend" in large.bound_tools and DOCUMENT_TOOL not in large.bound_tools


def test_both_route_puts_passages_before_planning_and_keeps_both_kinds_of_claims():
    graph_claim = Claim(text="Lucas Marchand is valued at 12 M€ (2024-12-15).", nature="verified",
                        evidence_ids=["Player:1", "Valuation:1-2024-12-15"])
    rule_claim = registration_claim()
    agent, _, large, docs = make_agent(
        [RouteDecision(route="both", entity_names=["Lucas Marchand"])],
        [tool_call("value_trend", player_id=1), AIMessage("enough"),
         AgentDraft(answer="He is valued at 12 M€; FIFA allows three registrations a season.",
                    claims=[graph_claim, rule_claim])],
    )
    state = agent.run("What is Lucas Marchand worth, and how many clubs can he be registered with in a season?")
    answer = state["final"]
    assert state["route"] == "both"
    assert [step.tool for step in answer.trace] == ["resolve_entity", DOCUMENT_TOOL, "value_trend"]
    assert DOCUMENT_TOOL in large.bound_tools and "value_trend" in large.bound_tools
    first_planner_call = large.calls[0]
    assert any(getattr(message, "name", None) == DOCUMENT_TOOL for message in first_planner_call)
    assert answer.claims == [graph_claim, rule_claim] and not answer.refused
    assert len(docs.queries) == 1


def test_rule_vocabulary_widens_a_graph_route_to_both():
    agent, _, _, docs = make_agent([RouteDecision(route="graph")], [AIMessage("no tool"), AgentDraft()])
    state = agent.run("Under FIFA rules, how many clubs can a player join in one season?")
    assert state["route"] == "both" and len(docs.queries) == 1


def test_without_a_document_index_the_agent_behaves_as_before():
    agent, _, large, _ = make_agent([RouteDecision(route="documents")], [AIMessage("no tool"), AgentDraft()],
                                    documents=None)
    state = agent.run("Can a player be registered with three clubs in one season?")
    assert state["route"] == "graph" and DOCUMENT_TOOL not in large.bound_tools


def test_the_document_search_counts_in_the_six_call_budget():
    burst = AIMessage(content="", tool_calls=[
        {"name": "value_trend", "args": {"player_id": 1}, "id": f"c{i}"} for i in range(8)
    ])
    agent, _, _, _ = make_agent([RouteDecision(route="both")], [burst, AIMessage("done"), AgentDraft()])
    answer = agent.ask("What is player 1 worth and what do FIFA rules say about loans?")
    succeeded = [step for step in answer.trace if step.succeeded]
    assert len(succeeded) == 6 and succeeded[0].tool == DOCUMENT_TOOL
    assert any("budget" in step.summary for step in answer.trace if not step.succeeded)


# ---------- refusals ----------


def test_none_route_refuses_with_a_fixed_text_and_no_writer():
    agent, _, large, docs = make_agent([RouteDecision(route="none", reason="Women's football is not covered.")])
    answer = agent.ask("Who is the top scorer of the 2026 Women's Super League?")
    assert answer.refused and answer.claims == [] and large.calls == [] and docs.queries == []
    assert answer.answer.startswith("This is not in our data") and "7 leagues" in answer.answer


def test_transfer_figures_before_2015_are_refused_before_any_llm_call():
    agent, small, large, _ = make_agent()
    answer = agent.ask("What fee did Real Madrid pay Tottenham in 2013?")
    assert answer.refused and small.calls == [] and large.calls == []
    assert "2015/16" in answer.answer and "2013" in answer.answer and "not guess" in answer.answer


def test_documents_without_a_relevant_passage_are_not_cited():
    off_topic = [dict(PASSAGES[0], dense_score=0.41, score=0.5)]
    agent, _, large, _ = make_agent([RouteDecision(route="documents")], [], documents=FakeDocuments(off_topic))
    answer = agent.ask("What is the capital of Australia?")
    assert answer.refused and large.calls == []  # the writer is never asked to improvise
    assert "not in our data" in answer.answer and "no passage" in answer.answer
    assert answer.trace[0].tool == DOCUMENT_TOOL and answer.trace[0].summary.startswith("verified: 0")


def test_an_answer_without_any_verified_claim_becomes_a_refusal():
    invented = registration_claim(evidence="Doc:fifa_rstp_2025#article-99")
    agent, _, _, _ = make_agent(
        [RouteDecision(route="documents")],
        [AgentDraft(answer="Real Madrid paid 100 M€ for Bale.", claims=[invented])],
    )
    answer = agent.ask("Can a player be registered with three clubs in one season?")
    assert answer.refused and answer.claims == [] and "100" not in answer.answer
    assert answer.removed_claims[0].removal_reason.startswith("document passage not retrieved")


# ---------- document-citation verifier ----------


def verify(claim: Claim, question: str = "Can a player be registered with three clubs?") -> str | None:
    """Run the documents route with one scripted claim and return its removal reason (None when kept)."""
    agent, _, _, _ = make_agent([RouteDecision(route="documents")], [AgentDraft(answer="x", claims=[claim])])
    answer = agent.ask(question)
    return None if answer.claims else answer.removed_claims[0].removal_reason


def test_a_supported_document_claim_is_kept():
    assert verify(registration_claim()) is None


@pytest.mark.parametrize(
    ("claim", "reason"),
    [
        (registration_claim(text="FIFA RSTP, Article 5: a player may be registered with a maximum of 9 clubs."),
         "number(s) not found in the cited passages: 9"),
        (registration_claim(text="FIFA RSTP, Article 7: a player may be registered with three clubs."),
         "article(s) not found in the cited passages: 7"),
        (registration_claim(text='The rule says "players can be registered with any number of clubs".'),
         "quotation not found in the cited passages"),
        (registration_claim(evidence="Doc:fifa_rstp_2025#article-6"), "document passage not retrieved in this run"),
        (registration_claim(nature="rumour"), "nature is 'rumour' but documents state rules or facts"),
    ],
)
def test_unsupported_document_claims_are_removed(claim, reason):
    assert verify(claim).startswith(reason)


def test_quotes_and_section_level_citations_are_accepted():
    quote = registration_claim(text='FIFA RSTP, Article 5: "a player is only eligible to play official matches for '
                                    'two clubs".')
    assert verify(quote) is None
    section = registration_claim(evidence="Doc:fifa_rstp_2025#article-5-part2",
                                 text="Article 5 also protects the sporting integrity of the competition.")
    assert verify(section) is None
    passages = {ARTICLE_5_PART2: "part two"}
    assert cited_passages(ARTICLE_5, passages) == ["part two"] and cited_passages(LOAN, passages) == []


def test_a_document_claim_cannot_borrow_a_figure_from_the_graph():
    graph_numbers = {12_000_000.0}
    claim = registration_claim(text="FIFA RSTP, Article 5 caps the fee at 12 M€.")
    passages = {ARTICLE_5: f"{RSTP}\nArticle 5 Registration\n{PASSAGES[0]['text']}"}
    reason = claim_problem(claim, {}, set(), graph_numbers, passages, set())
    assert reason.startswith("number(s) not found in the cited passages")


def test_a_document_claim_cannot_take_a_figure_from_the_question():
    claim = registration_claim(text="FIFA RSTP, Article 5: a player may be registered with 4 clubs in a season.")
    reason = verify(claim, question="Can a player be registered with 4 clubs in one season?")
    assert reason.startswith("number(s) not found in the cited passages: 4")


def test_spelled_out_numbers_of_a_document_claim_are_checked():
    wrong = registration_claim(text="FIFA RSTP, Article 5: a player may be registered with five clubs in a season.")
    assert verify(wrong).startswith("number(s) not found in the cited passages: five")
    assert verify(registration_claim()) is None  # "three" and "two" are in the passage


def test_prose_with_an_unsupported_figure_is_rebuilt_from_the_claims():
    claim = registration_claim()
    agent, _, _, _ = make_agent(
        [RouteDecision(route="documents")], [AgentDraft(answer="Yes, up to 9 clubs per season.", claims=[claim])]
    )
    answer = agent.ask("Can a player be registered with three clubs in one season?")
    assert answer.answer == claim.text


# ---------- scope rules ----------


def test_scope_rules():
    assert coverage_refusal("What fee did Real Madrid pay Tottenham in 2013?")
    assert coverage_refusal("How did the 1995 Bosman ruling change transfers?") is None
    assert coverage_refusal("Which left-backs under 23 are valued below 10M euros in the Premier League?") is None
    # Birth years filter players the graph holds: they are not dates of the transfer data.
    assert coverage_refusal("Which players born in 2003 are valued under 10M euros?") is None
    assert coverage_refusal("Clubs that signed players born before 2000 for more than 50M") is None
    assert coverage_refusal("Which players born in 2003 joined Chelsea in 2013?")  # the 2013 move is still refused
    assert "7 leagues" in scope_reason("Who did Inter Miami sign in the MLS?")
    assert needs_documents("Is third-party ownership allowed?") and not needs_documents("Who sold the most?")
    assert "no passage" in not_in_data_answer("What is the capital of Australia?", documents_searched=True)


# ---------- service contract ----------


def test_service_returns_the_shared_contract():
    claim = registration_claim()
    agent, _, _, _ = make_agent([RouteDecision(route="documents")], [AgentDraft(answer="Yes.", claims=[claim])])
    result = service.ask("Can a player be registered with three clubs in one season?", agent=agent)
    assert {"answer", "claims", "citations", "refused", "route", "tool_calls", "latency_s"} <= set(result)
    assert result["route"] == "documents" and result["refused"] is False
    assert result["claims"][0]["source"] == "documents"
    assert result["citations"] == [{"id": ARTICLE_5, "label": f"{RSTP}, Article 5 Registration", "url": RSTP_URL}]
    assert "**Sources**" in result["answer"] and RSTP_URL in result["answer"]
    assert result["tool_calls"][0]["tool"] == DOCUMENT_TOOL


def test_service_labels_graph_citations_with_names_and_links():
    claim = Claim(text="Diogo Santos is a Left-Back valued at 9 M€.", nature="verified",
                  evidence_ids=["Player:5", "Club:7"])
    agent, _, _, _ = make_agent(
        [RouteDecision(route="graph")],
        [tool_call("search_players", sub_position="Left-Back", max_age=23), AIMessage("ok"),
         AgentDraft(answer="Diogo Santos.", claims=[claim])],
    )
    result = service.ask("Which left-backs under 23 are valued below 10M euros?", agent=agent)
    player = result["citations"][0]
    assert player["label"] == "Diogo Santos" and player["url"].endswith("/profil/spieler/5")
    assert result["claims"][0]["source"] == "graph" and result["route"] == "graph"


def test_service_refusal_has_no_citation():
    agent, _, _, _ = make_agent()
    result = service.ask("What fee did Real Madrid pay Tottenham in 2013?", agent=agent)
    assert result["refused"] and result["route"] == "none" and not result["citations"]
    assert result["claims"] == [] and result["tool_calls"] == []


# ---------- LLM client robustness (OpenRouter) ----------


def test_tool_calls_written_as_text_are_recovered():
    names = {"search_players", DOCUMENT_TOOL}
    tagged = AIMessage('<tool_call>{"name": "search_documents", "arguments": {"query": "loan length"}}</tool_call>')
    recovered = recover_tool_calls(tagged, names)
    assert recovered.tool_calls[0]["name"] == DOCUMENT_TOOL and recovered.tool_calls[0]["args"]["query"]
    bare = AIMessage('{"name": "search_players", "parameters": {"sub_position": "Left-Back",}}')
    assert recover_tool_calls(bare, names).tool_calls[0]["args"] == {"sub_position": "Left-Back"}
    unknown = AIMessage('{"name": "drop_database", "arguments": {}}')
    assert recover_tool_calls(unknown, names).tool_calls == []
    plain = AIMessage("The answer is 42.")
    assert recover_tool_calls(plain, names) is plain


def test_invalid_tool_call_arguments_are_repaired():
    message = AIMessage(content="", invalid_tool_calls=[
        {"name": "search_players", "args": '```json\n{"max_age": 23}\n```', "id": "x1", "error": "bad json"}
    ])
    repaired = recover_tool_calls(message, {"search_players"})
    assert repaired.tool_calls == [{"name": "search_players", "args": {"max_age": 23}, "id": "x1",
                                    "type": "tool_call"}]


def test_lenient_json_parsing():
    assert parse_json_object('Here: {"a": [1, 2,], "b": "x",} thanks') == {"a": [1, 2], "b": "x"}
    assert parse_json_object('{"a": 1} and then {"b": 2}') == {"a": 1}
    with pytest.raises(ValueError):
        parse_json_object("no json here")


def use_openrouter(monkeypatch, **extra: str) -> None:
    """Point the settings to an OpenRouter-like endpoint (no request is ever sent)."""
    monkeypatch.setenv("LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("LLM_MODEL_LARGE", "openai/gpt-oss-120b")
    monkeypatch.setenv("LLM_FALLBACK_MODELS", "")
    for key, value in extra.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()


def test_fallback_models_build_a_chain(monkeypatch):
    use_openrouter(monkeypatch, LLM_FALLBACK_MODELS="meta-llama/llama-3.3-70b-instruct:free, openai/gpt-oss-120b")
    model = llm.get_chat_model("large")
    assert type(model).__name__ == "RunnableWithFallbacks"
    assert [fallback.model_name for fallback in model.fallbacks] == ["meta-llama/llama-3.3-70b-instruct:free"]
    assert llm.primary_model(model).model_name == "openai/gpt-oss-120b"
    assert model.bind_tools([]) is not None  # the chain still accepts tools
    assert llm.primary_model(model).default_headers["X-Title"] == "Football Scout Assistant"


def test_malformed_200_replies_are_retried_with_backoff(monkeypatch):
    use_openrouter(monkeypatch, LLM_EXTRA_ATTEMPTS="2")
    model = llm.get_chat_model("large")
    from langchain_openai import ChatOpenAI  # pylint: disable=import-outside-toplevel

    replies: list[Any] = [ValueError({"message": "Provider returned error", "code": 502}),
                          KeyError("choices"), AIMessage("fine")]

    def fake_generate(self, messages, stop=None, run_manager=None, **kwargs):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return ChatResult(generations=[ChatGeneration(message=reply)])

    sleeps: list[float] = []
    monkeypatch.setattr(ChatOpenAI, "_generate", fake_generate)
    monkeypatch.setattr(llm.time, "sleep", sleeps.append)
    assert model.invoke("hi").content == "fine" and len(sleeps) == 2
    replies[:] = [ValueError("down")] * 3
    with pytest.raises(ValueError):
        model.invoke("hi")
    assert all(0 <= delay <= llm.BACKOFF_MAX_S for delay in sleeps)


def test_resilient_model_recovers_tool_calls_of_bound_tools(monkeypatch):
    use_openrouter(monkeypatch)
    from langchain_openai import ChatOpenAI  # pylint: disable=import-outside-toplevel

    def fake_generate(self, messages, stop=None, run_manager=None, **kwargs):
        text = '<tool_call>{"name": "search_documents", "arguments": {"query": "loans"}}</tool_call>'
        return ChatResult(generations=[ChatGeneration(message=AIMessage(text))])

    monkeypatch.setattr(ChatOpenAI, "_generate", fake_generate)
    tools = ToolBox(FakePlayers(), FakeClubs(), FakeGds(), FakeRumours(), documents=FakeDocuments())
    bound = llm.get_chat_model("large").bind_tools(tools.as_langchain_tools({DOCUMENT_TOOL}))
    reply = bound.invoke("What are the loan rules?")
    assert reply.tool_calls[0]["name"] == DOCUMENT_TOOL and reply.tool_calls[0]["args"] == {"query": "loans"}


# ---------- fixes from the first real evaluation (generic behaviours, no test question) ----------

AGENT_FEES = "Doc:fifa_football_agent_regulations#article-15"
FEE_PASSAGE = {
    "chunk_id": "fifa_football_agent_regulations#article-15", "doc_id": "fifa_football_agent_regulations",
    "title": "FIFA Football Agent Regulations", "section": "Article 15 Service fee cap",
    "source_url": "https://example.org/fifa-agents.pdf", "score": 0.85, "dense_score": 0.80,
    "text": "Releasing Entity: 10% of the Transfer Compensation. Individual or Engaging Entity: 5% of the "
            "remuneration up to USD 200,000, 3% above.",
}


def test_an_empty_draft_is_written_again_once_when_tools_returned_data():
    claim = registration_claim()
    drafts = [AgentDraft(answer="Three clubs.", claims=[]), AgentDraft(answer="x", claims=[claim])]
    agent, _, large, _ = make_agent([RouteDecision(route="documents")], drafts)
    answer = agent.ask("Can a player be registered with three clubs in one season?")
    assert not answer.refused and answer.claims == [claim]
    assert len(large.calls) == 2 and ARTICLE_5 in large.calls[1][-1].content  # the retry names the evidence


def test_a_second_empty_draft_still_ends_in_a_refusal():
    agent, _, large, _ = make_agent([RouteDecision(route="documents")], [AgentDraft(), AgentDraft()])
    answer = agent.ask("Can a player be registered with three clubs in one season?")
    assert answer.refused and len(large.calls) == 2


def test_no_writer_retry_after_the_time_budget(monkeypatch):
    import app.agent.graph as graph_module  # pylint: disable=import-outside-toplevel

    monkeypatch.setattr(graph_module, "MAX_RETRY_SECONDS", 0.0)
    agent, _, large, _ = make_agent([RouteDecision(route="documents")], [AgentDraft(), AgentDraft()])
    answer = agent.ask("Can a player be registered with three clubs in one season?")
    assert answer.refused and len(large.calls) == 1  # a second writer call would exceed the time budget


def test_the_main_entity_is_cited_with_its_detail_rows():
    claim = Claim(text="Lucas Marchand peaked at 12 M€ (2024-12-15).", nature="verified",
                  evidence_ids=["Valuation:1-2024-12-15"])
    agent, _, _, _ = make_agent([RouteDecision(route="graph", entity_names=["Lucas Marchand"])],
                                [tool_call("value_trend", player_id=1), AIMessage("done"),
                                 AgentDraft(answer="He peaked at 12 M€.", claims=[claim])])
    answer = agent.ask("What was Lucas Marchand's peak value?")
    assert answer.claims[0].evidence_ids == ["Player:1", "Valuation:1-2024-12-15"]


def test_an_entity_no_tool_returned_is_never_added():
    claim = Claim(text="Diogo Santos is a Left-Back.", nature="verified", evidence_ids=["Valuation:1-2024-12-15"])
    agent, _, _, _ = make_agent([RouteDecision(route="graph")],
                                [tool_call("value_trend", player_id=1), AIMessage("done"),
                                 AgentDraft(answer="x", claims=[claim])])
    kept = agent.ask("Is Diogo Santos a left-back?").claims
    assert kept[0].evidence_ids[0] == "Player:1" and "Player:5" not in kept[0].evidence_ids


def test_a_summary_that_drops_the_figures_is_replaced_by_the_claims():
    claim = Claim(text="SC Alvorada earned €50000000 from 2 sales to the Premier League.", nature="verified",
                  evidence_ids=["Club:7", "Competition:GB1"])
    agent, _, _, _ = make_agent([RouteDecision(route="graph", entity_names=["SC Alvorada"])],
                                [tool_call("club_pipeline", club_id=7), AIMessage("done"),
                                 AgentDraft(answer="The Premier League brings SC Alvorada the most money.",
                                            claims=[claim])])
    answer = agent.ask("Which league brings SC Alvorada the most money?")
    assert answer.answer == "SC Alvorada earned €50,000,000 from 2 sales to the Premier League."


def test_a_summary_may_skip_the_intermediate_points_of_a_series():
    series = Claim(text="Lucas Marchand went from €3,000,000 (2022-06-30) to €7,000,000 (2023-06-30) and "
                        "€12,000,000 (2024-12-15).", nature="verified", evidence_ids=["Player:1"])
    prose = "Lucas Marchand's value rose from €3M in 2022 to €12M in December 2024."
    agent, _, _, _ = make_agent([RouteDecision(route="graph", entity_names=["Lucas Marchand"])],
                                [tool_call("value_trend", player_id=1), AIMessage("done"),
                                 AgentDraft(answer=prose, claims=[series])])
    assert agent.ask("How did Lucas Marchand's value evolve?").answer == prose


def test_a_summary_that_keeps_the_figures_is_kept():
    claim = Claim(text="SC Alvorada earned €50,000,000 from the Premier League.", nature="verified",
                  evidence_ids=["Club:7", "Competition:GB1"])
    prose = "The Premier League brings SC Alvorada the most money: €50M."
    agent, _, _, _ = make_agent([RouteDecision(route="graph", entity_names=["SC Alvorada"])],
                                [tool_call("club_pipeline", club_id=7), AIMessage("done"),
                                 AgentDraft(answer=prose, claims=[claim])])
    assert agent.ask("Which league brings SC Alvorada the most money?").answer == prose


def test_a_rule_applied_to_a_graph_amount_cites_both_sources():
    rule = Claim(text="FIFA Football Agent Regulations, Article 15: an agent of the releasing club may charge at most "
                      "10% of the transfer compensation, i.e. €5,000,000 on the €50,000,000 received.",
                 nature="verified", evidence_ids=[AGENT_FEES])
    agent, _, _, _ = make_agent(
        [RouteDecision(route="both", entity_names=["SC Alvorada"])],
        [tool_call("club_pipeline", club_id=7), AIMessage("done"), AgentDraft(answer="x", claims=[rule])],
        documents=FakeDocuments([FEE_PASSAGE]),
    )
    answer = agent.ask("What could an agent of SC Alvorada charge, under the FIFA agent rules, on its sales "
                       "to the Premier League?")
    assert answer.removed_claims == [] and len(answer.claims) == 1
    assert AGENT_FEES in answer.claims[0].evidence_ids and "Competition:GB1" in answer.claims[0].evidence_ids


def test_a_graph_amount_restated_as_a_rule_is_still_removed():
    rule = Claim(text="FIFA Football Agent Regulations, Article 15 caps the fee at €50,000,000.", nature="verified",
                 evidence_ids=[AGENT_FEES])
    agent, _, _, _ = make_agent(
        [RouteDecision(route="both", entity_names=["SC Alvorada"])],
        [tool_call("club_pipeline", club_id=7), AIMessage("done"), AgentDraft(answer="x", claims=[rule])],
        documents=FakeDocuments([FEE_PASSAGE]),
    )
    answer = agent.ask("What is the agent fee cap under the FIFA rules for SC Alvorada's sales?")
    assert answer.claims == [] and answer.removed_claims[0].evidence_ids == [AGENT_FEES]


def test_a_rule_applied_to_an_amount_of_the_question_is_accepted():
    rule = Claim(text="FIFA Football Agent Regulations, Article 15: at most 10% of the transfer compensation, "
                      "i.e. €3,000,000 on a €30,000,000 transfer.", nature="verified", evidence_ids=[AGENT_FEES])
    wrong = Claim(text="FIFA Football Agent Regulations, Article 15: at most €4,000,000 on a €30,000,000 transfer.",
                  nature="verified", evidence_ids=[AGENT_FEES])
    agent, _, _, _ = make_agent([RouteDecision(route="documents")],
                                [AgentDraft(answer="x", claims=[rule, wrong])], documents=FakeDocuments([FEE_PASSAGE]))
    answer = agent.ask("How much can the selling club's agent charge on a €30M transfer?")
    assert answer.claims == [rule] and answer.removed_claims[0].text == wrong.text


def test_out_of_bounds_limits_are_clamped_instead_of_failing():
    agent, _, _, _ = make_agent()
    result = agent.tools.run("club_pipeline", {"club_id": 7, "limit": 100})
    assert result.error is None and result.data["total_transfers"] == 4


def test_neighbouring_passages_are_marked_as_context():
    neighbour = dict(PASSAGES[1], context_of="fifa_rstp_2025#article-5")
    agent, _, _, _ = make_agent(documents=FakeDocuments([PASSAGES[0], neighbour]))
    passages = agent.tools.run(DOCUMENT_TOOL, {"query": "registration", "k": 5}).data["passages"]
    assert passages[1]["context_of"] == ARTICLE_5 and "context_of" not in passages[0]


def test_claim_accepts_common_key_variants():
    """A writer that says `claim`/`evidence` instead of `text`/`evidence_ids` must not lose the answer."""
    from app.models.agent import Claim  # pylint: disable=import-outside-toplevel

    claim = Claim.model_validate({"claim": "Three clubs per season.", "evidence": "Doc:rstp#article-5"})
    assert claim.text == "Three clubs per season."
    assert claim.evidence_ids == ["Doc:rstp#article-5"]
    assert claim.nature == "verified"
