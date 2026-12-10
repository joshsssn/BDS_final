"""One-call entry point to the agent for the Gradio app and the notebook (BDS project).

    from app.agent.service import ask
    result = ask("Can a player be registered with three clubs in one season?")

`ask` returns a plain dict (shared contract of the project):

- `answer`: markdown text, followed by its numbered sources;
- `claims`: kept claims `{"text", "nature", "evidence_ids", "source"}` (`source`: graph, documents or both);
- `citations`: `{"id", "label", "url"?}` for every evidence id of the kept claims, in order of first use;
- `refused` (bool), `route` (`graph` | `documents` | `both` | `none`), `tool_calls` (the trace), `latency_s`;
- also `removed_claims` (with the verifier's reason) and `needs_clarification`.

The agent is built once per process: Neo4j client from the settings, document index from `RAG_INDEX_DIR`
(`data/rag_index` by default). Without a document index the agent still answers graph questions.
"""

import logging
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

from app.agent.graph import DOC_PREFIX, ScoutAgent
from app.agent.tools import DOCUMENT_TOOL, DocumentSearch, ToolBox, ToolResult
from app.database.neo4j import Neo4jClient, get_client
from app.models.agent import AgentAnswer, Claim
from app.services.clubs import ClubService
from app.services.gds import GdsService
from app.services.players import PlayerService
from app.services.rumours import RumourService

logger = logging.getLogger(__name__)

TRANSFERMARKT = "https://www.transfermarkt.com"
GRAPH_DOWN = (
    "The transfer graph is not reachable right now, so I cannot answer questions on players, clubs or transfers. "
    "Questions on the rules (FIFA, UEFA) still work."
)


def document_search() -> DocumentSearch | None:
    """`rag.retrieve.search` when a document index exists, else None (the agent then uses the graph only)."""
    from rag.retrieve import default_index_dir, get_retriever  # pylint: disable=import-outside-toplevel

    if not (Path(default_index_dir()) / "embeddings.npy").exists():
        logger.warning(f"no document index in {default_index_dir()}: run `python -m rag.index`")
        return None
    # The best passages come with the next and previous parts of their section: a rule cut by the chunking
    # (a list of limits split across two parts) reaches the writer whole.
    return lambda query, k: get_retriever().with_context(get_retriever().search(query, k=k))


def build_toolbox(db: Neo4jClient, documents: DocumentSearch | None = None) -> ToolBox:
    """Graph tools on `db`, plus `search_documents` when a document search is given."""
    return ToolBox(PlayerService(db), ClubService(db), GdsService(db), RumourService(db), documents=documents)


@lru_cache(maxsize=1)
def get_agent() -> ScoutAgent:
    """Process-wide agent (models and clients are reused across questions)."""
    return ScoutAgent(build_toolbox(get_client(), document_search()))


def warm_up() -> None:
    """Load the embedding model and the index in the background, so the first question does not wait for them."""

    def load() -> None:
        try:
            if get_agent().tools.documents is not None:
                get_agent().tools.documents("warm up", 1)
        except Exception:  # pylint: disable=broad-exception-caught
            logger.exception("warm-up of the document index failed")

    threading.Thread(target=load, daemon=True).start()


def ask(question: str, agent: ScoutAgent | None = None) -> dict[str, Any]:
    """Answer `question` with the agent and return the shared result dict (see the module docstring)."""
    agent = agent or get_agent()
    started = time.perf_counter()
    state = agent.run(question)
    final: AgentAnswer = state["final"]
    route = state.get("route", "graph")
    results: list[ToolResult] = state.get("results", [])
    if final.refused and route in ("graph", "both") and graph_failed(results):
        final = final.model_copy(update={"answer": GRAPH_DOWN})
    citations = build_citations(final.claims, results)
    return {
        "answer": to_markdown(final, citations),
        "claims": [claim_row(claim) for claim in final.claims],
        "citations": citations,
        "refused": final.refused,
        "route": route,
        "tool_calls": [step.model_dump() for step in final.trace],
        "latency_s": round(time.perf_counter() - started, 2),
        "removed_claims": [claim_row(claim) for claim in final.removed_claims],
        "needs_clarification": final.needs_clarification,
    }


def graph_failed(results: list[ToolResult]) -> bool:
    """True when every graph tool call failed on the database connection."""
    graph = [result for result in results if result.tool != DOCUMENT_TOOL]
    markers = ("ServiceUnavailable", "SessionExpired", "Connection refused", "Couldn't connect")
    return bool(graph) and all(result.error and any(m in result.error for m in markers) for result in graph)


def claim_source(claim: Claim) -> str:
    """`documents`, `graph` or `both`, from the kind of ids a claim cites."""
    documents = any(evidence.startswith(DOC_PREFIX) for evidence in claim.evidence_ids)
    graph = any(not evidence.startswith(DOC_PREFIX) for evidence in claim.evidence_ids)
    return "both" if documents and graph else "documents" if documents else "graph"


def claim_row(claim: Claim) -> dict[str, Any]:
    """Plain dict of a claim."""
    row = {"text": claim.text, "nature": claim.nature, "evidence_ids": claim.evidence_ids}
    row["source"] = claim_source(claim)
    if claim.removal_reason:
        row["removal_reason"] = claim.removal_reason
    return row


def walk(data: Any) -> Iterable[dict[str, Any]]:
    """Every dict nested in tool data."""
    if isinstance(data, dict):
        yield data
        for value in data.values():
            yield from walk(value)
    elif isinstance(data, (list, tuple)):
        for value in data:
            yield from walk(value)


def known_labels(results: list[ToolResult]) -> tuple[dict[str, str], dict[str, str]]:
    """Readable labels of graph ids found in the tool data, and title/section/url of retrieved passages."""
    labels: dict[str, str] = {}
    urls: dict[str, str] = {}
    for result in results:
        if result.error:
            continue
        for row in walk(result.data):
            if result.tool == DOCUMENT_TOOL and "id" in row and "document" in row:
                labels[row["id"]] = f"{row['document']}, {row.get('section', '')}".strip(", ")
                if row.get("source_url"):
                    urls[row["id"]] = row["source_url"]
                continue
            name = row.get("name") or row.get("player_name")
            if row.get("player_id") is not None and name:
                labels.setdefault(f"Player:{row['player_id']}", str(name))
            club_name = row.get("club_name") or (row.get("name") if "player_id" not in row else None)
            if row.get("club_id") is not None and club_name:
                labels.setdefault(f"Club:{row['club_id']}", str(club_name))
            if row.get("kind") in ("player", "club") and row.get("id") is not None and row.get("name"):
                labels.setdefault(f"{row['kind'].capitalize()}:{row['id']}", str(row["name"]))
    return labels, urls


def evidence_url(evidence: str) -> str | None:
    """Public page of a graph id (Transfermarkt ids are the graph ids), or None."""
    label, _, key = evidence.partition(":")
    if label == "Player" and key.isdigit():
        return f"{TRANSFERMARKT}/-/profil/spieler/{key}"
    if label == "Club" and key.isdigit():
        return f"{TRANSFERMARKT}/-/startseite/verein/{key}"
    if label == "Competition" and key:
        return f"{TRANSFERMARKT}/-/startseite/wettbewerb/{key}"
    if label == "Article" and key.startswith("http"):
        return key
    return None


def build_citations(claims: list[Claim], results: list[ToolResult]) -> list[dict[str, str]]:
    """One citation per distinct evidence id of the kept claims, in order of first use."""
    labels, urls = known_labels(results)
    citations: list[dict[str, str]] = []
    seen: set[str] = set()
    for claim in claims:
        for evidence in claim.evidence_ids:
            if evidence in seen:
                continue
            seen.add(evidence)
            citation = {"id": evidence, "label": labels.get(evidence, evidence)}
            if evidence.startswith(DOC_PREFIX):
                for key, url in urls.items():  # a section cited without its part suffix
                    if key == evidence or key.startswith(f"{evidence}-part"):
                        citation["url"] = url
                        citation["label"] = labels.get(key, evidence)
                        break
            elif evidence_url(evidence):
                citation["url"] = evidence_url(evidence)
            citations.append(citation)
    return citations


def to_markdown(final: AgentAnswer, citations: list[dict[str, str]]) -> str:
    """Answer text followed by its numbered sources."""
    if not citations:
        return final.answer
    lines = [final.answer, "", "**Sources**"]
    for number, citation in enumerate(citations, 1):
        label = citation["label"]
        if label != citation["id"]:
            label += f" (`{citation['id']}`)"
        lines.append(f"{number}. [{label}]({citation['url']})" if citation.get("url") else f"{number}. {label}")
    return "\n".join(lines)
